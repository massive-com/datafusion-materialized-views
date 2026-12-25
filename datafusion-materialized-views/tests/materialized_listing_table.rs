// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::{
    borrow::Cow,
    collections::HashMap,
    fs::File,
    ops::Deref,
    sync::Arc,
    time::{Duration, SystemTime},
};

use anyhow::{bail, Context, Result};
use arrow::{array::StringArray, compute::concat_batches, util::pretty};
use arrow_schema::{DataType, SchemaRef};
use datafusion::{
    catalog::{Session, TableProvider},
    datasource::{
        file_format::{parquet::ParquetFormat, FileFormat},
        listing::{ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl},
    },
    execution::{
        object_store::{DefaultObjectStoreRegistry, ObjectStoreRegistry},
        runtime_env::RuntimeEnvBuilder,
    },
    prelude::{SessionConfig, SessionContext},
};
use datafusion_common::{
    metadata::ScalarAndMetadata, Constraints, DataFusionError, ParamValues, ScalarValue,
    Statistics, TableReference,
};
use datafusion_expr::{
    col, dml::InsertOp, Expr, JoinType, LogicalPlan, LogicalPlanBuilder, SortExpr,
    TableProviderFilterPushDown, TableType,
};
use datafusion_materialized_views::materialized::{
    dependencies::{mv_dependencies, stale_files},
    file_metadata::{DefaultFileMetadataProvider, FileMetadata},
    register_materialized,
    row_metadata::RowMetadataRegistry,
    ListingTableLike, Materialized,
};
use datafusion_physical_plan::{collect, ExecutionPlan};
use futures::{StreamExt, TryStreamExt};
use itertools::{Either, Itertools};
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use tempfile::TempDir;
use url::Url;

/// Configuration for a materialized listing table
struct MaterializedListingConfig {
    /// Path in object storage where the materialized data will be stored
    table_path: ListingTableUrl,
    /// The query defining the view to be materialized
    query: LogicalPlan,
    /// Additional configuration options
    options: Option<MaterializedListingOptions>,
}

struct MaterializedListingOptions {
    file_extension: String,
    format: Arc<dyn FileFormat>,
    table_partition_cols: Vec<String>,
    file_sort_order: Vec<Vec<SortExpr>>,
}

/// A materialized [`ListingTable`].
#[derive(Debug)]
struct MaterializedListingTable {
    /// The underlying [`ListingTable`]
    inner: ListingTable,
    /// The query defining this materialized view
    query: LogicalPlan,
    /// The Arrow schema of the query
    schema: SchemaRef,
}

impl ListingTableLike for MaterializedListingTable {
    fn table_paths(&self) -> Vec<ListingTableUrl> {
        <ListingTable as ListingTableLike>::table_paths(&self.inner)
    }

    fn partition_columns(&self) -> Vec<String> {
        <ListingTable as ListingTableLike>::partition_columns(&self.inner)
    }

    fn file_ext(&self) -> String {
        self.inner.file_ext()
    }
}

impl Materialized for MaterializedListingTable {
    fn query(&self) -> LogicalPlan {
        self.query.clone()
    }
}

struct TestContext {
    _dir: TempDir,
    ctx: SessionContext,
}

impl Deref for TestContext {
    type Target = SessionContext;

    fn deref(&self) -> &Self::Target {
        &self.ctx
    }
}

async fn setup() -> Result<TestContext> {
    let _ = env_logger::builder().is_test(true).try_init();

    // All custom table providers must be registered using the `register_materialized` and/or `register_listing_table` APIs.
    register_materialized::<MaterializedListingTable>();

    // Override the object store with one rooted in a temporary directory

    let dir = TempDir::new().context("create tempdir")?;
    let store = LocalFileSystem::new_with_prefix(&dir)
        .map(Arc::new)
        .context("create local file system object store")?;

    let registry = Arc::new(DefaultObjectStoreRegistry::new());
    registry
        .register_store(&Url::parse("file://").unwrap(), store)
        .context("register file system store")
        .expect("should replace existing object store at file://");

    let ctx = SessionContext::new_with_config_rt(
        SessionConfig::new()
            .with_collect_statistics(false)
            .with_target_partitions(1),
        RuntimeEnvBuilder::new()
            .with_object_store_registry(registry)
            .build_arc()
            .context("create RuntimeEnv")?,
    );

    // Now register the `mv_dependencies` and `stale_files` UDTFs
    // They have `FileMetadata` and `RowMetadataRegistry` as dependencies.

    let file_metadata = Arc::new(FileMetadata::new(
        Arc::clone(ctx.state().catalog_list()),
        Arc::new(DefaultFileMetadataProvider),
    ));
    let row_metadata_registry = Arc::new(RowMetadataRegistry::new(Arc::clone(&file_metadata)));

    ctx.register_udtf(
        "mv_dependencies",
        mv_dependencies(
            Arc::clone(ctx.state().catalog_list()),
            Arc::clone(&row_metadata_registry),
            ctx.state().config_options(),
        ),
    );
    ctx.register_udtf(
        "stale_files",
        stale_files(
            Arc::clone(ctx.state().catalog_list()),
            Arc::clone(&row_metadata_registry),
            Arc::clone(&file_metadata) as Arc<dyn TableProvider>,
            ctx.state().config_options(),
        ),
    );

    // Create a table with some data
    // Our materialized view will be derived from this table
    ctx.sql(
        "
        CREATE EXTERNAL TABLE t1 (num INTEGER, date TEXT, feed CHAR)
        STORED AS CSV
        PARTITIONED BY (date, feed)
        LOCATION 'file:///t1/'
    ",
    )
    .await?
    .show()
    .await?;

    ctx.sql(
        "INSERT INTO t1 VALUES
        (1, '2023-01-01', 'A'),
        (2, '2023-01-02', 'B'),
        (3, '2023-01-03', 'C'),
        (4, '2024-12-04', 'X'),
        (5, '2024-12-05', 'Y'),
        (6, '2024-12-06', 'Z')
    ",
    )
    .await?
    .collect()
    .await?;

    Ok(TestContext { _dir: dir, ctx })
}

impl TestContext {
    /// Registers `query` as a materialized view partitioned by `date`.
    fn register_date_mv(&self, name: &str, query: LogicalPlan) -> Result<()> {
        let mv = MaterializedListingTable::try_new(MaterializedListingConfig {
            table_path: ListingTableUrl::parse("file:///mv/")?,
            query,
            options: Some(MaterializedListingOptions {
                file_extension: ".parquet".into(),
                format: Arc::<ParquetFormat>::default(),
                table_partition_cols: vec!["date".into()],
                file_sort_order: vec![],
            }),
        })?;
        self.register_table(name, Arc::new(mv))?;
        Ok(())
    }
}

// A join input stays a dependency when none of its join keys can be read from file paths.
#[tokio::test]
async fn join_dependencies() -> Result<()> {
    let ctx = setup().await?;
    for (table, files) in [("rates", vec![("A", 1), ("B", 2)]), ("no_files", vec![])] {
        std::fs::create_dir_all(ctx._dir.path().join(table))?;
        for (feed, num) in files {
            let dir = ctx._dir.path().join(format!("{table}/feed={feed}"));
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("part.csv"), format!("num\n{num}\n"))?;
        }
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE {table} (num INTEGER, feed CHAR)
             STORED AS CSV PARTITIONED BY (feed) LOCATION 'file:///{table}/'"
        ))
        .await?;
    }

    // t1 has six dates and rates has two files. `num` is a data column, so nothing
    // here can tell which rates file a date reads: each date depends on both or neither.
    for (name, sql, source, pairs) in [
        (
            "data_key",
            "SELECT l.date, r.num FROM t1 l LEFT JOIN rates r ON l.num = r.num",
            "rates",
            12,
        ),
        (
            "payload",
            "SELECT l.date, r.num FROM t1 l CROSS JOIN rates r",
            "rates",
            12,
        ),
        (
            "filtered",
            "SELECT l.date FROM t1 l CROSS JOIN rates r WHERE r.num > 0",
            "rates",
            12,
        ),
        // An unused cross join input is not a dependency,
        (
            "unused",
            "SELECT l.date FROM t1 l CROSS JOIN rates r",
            "rates",
            0,
        ),
        // unless its row count reaches the result.
        (
            "counted",
            "SELECT l.date, COUNT(*) FROM t1 l CROSS JOIN rates r GROUP BY l.date",
            "rates",
            12,
        ),
        // A global aggregate yields a row even when its table has no files,
        (
            "no_input",
            "SELECT l.date FROM t1 l JOIN (SELECT COUNT(*) AS n FROM no_files) r ON l.num > r.n",
            "t1",
            6,
        ),
        // and so does the grand total of a ROLLUP.
        (
            "no_input_rollup",
            "SELECT l.date FROM t1 l JOIN (SELECT COUNT(*) AS n FROM no_files GROUP BY ROLLUP (num)) r
             ON l.num > r.n",
            "t1",
            6,
        ),
    ] {
        let df = ctx.sql(sql).await?;
        for (suffix, query) in [
            ("raw", df.clone().into_unoptimized_plan()),
            ("optimized", df.into_optimized_plan()?),
        ] {
            let mv = format!("{name}_{suffix}");
            ctx.register_date_mv(&mv, query)?;
            let count = ctx
                .sql(&format!(
                    "SELECT DISTINCT target, source_uri FROM mv_dependencies('{mv}')
                     WHERE source_table_name = '{source}'"
                ))
                .await?
                .count()
                .await?;
            assert_eq!(count, pairs, "{mv}");
        }
    }

    // A subplan optimized on its own holds its filter inside the scan. Tracing which
    // columns the query reads must keep `feed`, which only that filter uses.
    let filtered = ctx
        .sql("SELECT * FROM rates WHERE feed = 'A'")
        .await?
        .into_optimized_plan()?;
    let pushed = LogicalPlanBuilder::from(ctx.table("t1").await?.into_unoptimized_plan())
        .cross_join(filtered)?
        .project(vec![col("t1.date")])?
        .build()?;
    ctx.register_date_mv("pushed", pushed)?;
    let pairs = "SELECT DISTINCT target, source_uri FROM mv_dependencies('pushed')
                 WHERE source_table_name = 'rates'";
    assert_eq!(ctx.sql(pairs).await?.count().await?, 12);

    // The optimizer proves the aggregate's input empty. Its grand total matches no date,
    // so every date keeps its unmatched row and passes the filter.
    let unmatched = ctx
        .sql(
            "SELECT l.date FROM t1 l
             LEFT JOIN (
                SELECT 'x' AS tag, COUNT(*) AS n FROM no_files WHERE false GROUP BY ROLLUP (num)
             ) r ON l.num = r.n
             WHERE r.tag IS NULL OR l.date = '2023-01-01'",
        )
        .await?
        .into_optimized_plan()?;
    ctx.register_date_mv("empty_total", unmatched)?;
    let targets = "SELECT DISTINCT target FROM mv_dependencies('empty_total')";
    assert_eq!(ctx.sql(targets).await?.count().await?, 6);

    // Every date was built before feed B is rewritten, so the rewrite makes all of them stale.
    let built = SystemTime::now() + Duration::from_secs(60);
    let dates = [
        "2023-01-01",
        "2023-01-02",
        "2023-01-03",
        "2024-12-04",
        "2024-12-05",
        "2024-12-06",
    ];
    for date in dates {
        let dir = ctx._dir.path().join(format!("mv/date={date}"));
        std::fs::create_dir_all(&dir)?;
        File::create(dir.join("part.parquet"))?.set_modified(built)?;
    }
    let stale = "SELECT target FROM stale_files('data_key_raw') WHERE is_stale";
    assert_eq!(ctx.sql(stale).await?.count().await?, 0);
    File::open(ctx._dir.path().join("rates/feed=B/part.csv"))?
        .set_modified(built + Duration::from_secs(60))?;
    assert_eq!(ctx.sql(stale).await?.count().await?, dates.len());
    Ok(())
}

// Integration tests exercise ObjectStoreRowMetadataSource's production partition guard.
#[tokio::test]
async fn mixed_filter_dependencies() -> Result<()> {
    use datafusion::datasource::provider_as_source;
    use datafusion_expr::{lit, TableScanBuilder};

    let ctx = setup().await?;
    for table in ["trades_v2", "trades_v3"] {
        for date in ["2022-12-30", "2022-12-31", "2023-01-01"] {
            let dir = ctx._dir.path().join(format!("{table}/date={date}"));
            std::fs::create_dir_all(&dir)?;
            std::fs::write(
                dir.join("part.csv"),
                format!("sip_timestamp\n{date}T10:00:00\n"),
            )?;
        }
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE {table} (sip_timestamp TIMESTAMP, date TEXT)
             STORED AS CSV PARTITIONED BY (date) LOCATION 'file:///{table}/'"
        ))
        .await?;
    }

    let union = ctx.sql(
        "SELECT date FROM (
            SELECT date, sip_timestamp AS ts FROM trades_v2 WHERE date < '2023-01-01'
            UNION ALL
            SELECT date, sip_timestamp AS ts FROM trades_v3 WHERE date >= '2023-01-01'
         ) trades_union_v1
         WHERE date >= '2022-12-31' AND (date >= '2023-01-01' OR date_part('hour', ts) BETWEEN 9 AND 16)"
    ).await?.into_unoptimized_plan();

    // Pushed filters can reference columns absent from the scan projection.
    let scan = TableScanBuilder::new(
        "trades_v2",
        provider_as_source(ctx.table_provider("trades_v2").await?),
    )
    .with_projection(Some(vec![1]))
    .with_filters(vec![
        col("date").gt_eq(lit("2022-12-31")),
        col("date")
            .gt_eq(lit("2023-01-01"))
            .or(col("sip_timestamp").is_not_null()),
    ])
    .build()?;

    for (name, query, second_source) in [
        ("ordinary", union, "trades_v3"),
        ("pushed", LogicalPlan::TableScan(scan), "trades_v2"),
    ] {
        ctx.register_date_mv(name, query)?;
        let batches = ctx
            .sql(&format!(
                "SELECT target, source_uri FROM mv_dependencies('{name}') ORDER BY target"
            ))
            .await?
            .collect()
            .await?;
        datafusion::assert_batches_eq!(&[
            "+-----------------------------+--------------------------------------------+",
            "| target                      | source_uri                                 |",
            "+-----------------------------+--------------------------------------------+",
            "| file:///mv/date=2022-12-31/ | file:///trades_v2/date=2022-12-31/part.csv |",
            &format!("| file:///mv/date=2023-01-01/ | file:///{second_source}/date=2023-01-01/part.csv |"),
            "+-----------------------------+--------------------------------------------+",
        ], &batches);
    }

    // Extra matches on the right would eliminate the five unmatched targets.
    let outer = ctx
        .sql(
            "SELECT coalesce(r.date, l.date) AS date FROM t1 l
         LEFT JOIN (SELECT date FROM t1 WHERE date = '2023-01-02' OR feed = 'B') r
         ON l.date = r.date WHERE r.date IS NULL",
        )
        .await?
        .into_unoptimized_plan();
    ctx.register_date_mv("unmatched", outer)?;
    assert_eq!(
        ctx.sql("SELECT DISTINCT target FROM mv_dependencies('unmatched')")
            .await?
            .count()
            .await?,
        5
    );

    // The filter above the join keeps feed in the projection, which in turn
    // keeps the inequality in ON. Without it every left row would match.
    let above_join = ctx
        .sql(
            "SELECT coalesce(r.date, l.date) AS date FROM t1 l
         LEFT JOIN t1 r ON l.date = r.date AND l.feed <> r.feed
         WHERE r.date IS NULL AND (l.date = '2023-01-01' OR l.feed = 'B')",
        )
        .await?
        .into_unoptimized_plan();
    ctx.register_date_mv("above_join", above_join)?;
    let targets = ctx
        .sql("SELECT DISTINCT target FROM mv_dependencies('above_join') ORDER BY target")
        .await?
        .collect()
        .await?;
    datafusion::assert_batches_eq!(
        &[
            "+-----------------------------+",
            "| target                      |",
            "+-----------------------------+",
            "| file:///mv/date=2023-01-01/ |",
            "| file:///mv/date=2023-01-02/ |",
            "+-----------------------------+",
        ],
        &targets
    );

    // The same data column cannot be discarded when it defines the target.
    let required = ctx
        .sql("SELECT CAST(sip_timestamp AS DATE) AS date FROM trades_v2")
        .await?
        .into_unoptimized_plan();
    ctx.register_date_mv("required_key", required)?;
    let err = ctx
        .sql("SELECT * FROM mv_dependencies('required_key')")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains(
            "non-partition column from source table 'datafusion.public.trades_v2': sip_timestamp"
        ),
        "{err}"
    );
    Ok(())
}

#[tokio::test]
async fn test_materialized_listing_table_incremental_maintenance() -> Result<()> {
    let ctx = setup().await.context("setup")?;

    let query = ctx
        .sql(
            "
        SELECT
            COUNT(*) AS count,
            CAST(date_part('YEAR', date) AS INT) AS year
        FROM t1
        GROUP BY year
    ",
        )
        .await?
        .into_unoptimized_plan();

    let mv = Arc::new(MaterializedListingTable::try_new(
        MaterializedListingConfig {
            table_path: ListingTableUrl::parse("file:///m1/")?,
            query,
            options: Some(MaterializedListingOptions {
                file_extension: ".parquet".to_string(),
                format: Arc::<ParquetFormat>::default(),
                table_partition_cols: vec!["year".into()],
                file_sort_order: vec![vec![SortExpr {
                    expr: col("count"),
                    asc: true,
                    nulls_first: false,
                }]],
            }),
        },
    )?);

    ctx.register_table("m1", Arc::clone(&mv) as Arc<dyn TableProvider>)?;

    assert_eq!(
        refresh_materialized_listing_table(&ctx, "m1".into()).await?,
        vec![
            // The initial call should refresh all Hive partitions
            "file:///m1/year=2023/".to_string(),
            "file:///m1/year=2024/".to_string()
        ]
    );
    assert!(materialized_view_up_to_date(&ctx, &mv, "m1").await?);

    // Insert another row into the source table
    ctx.sql(
        "INSERT INTO t1 VALUES
        (7, '2024-12-07', 'W')",
    )
    .await?
    .collect()
    .await?;

    // Materialized view should be out of date now
    assert!(!materialized_view_up_to_date(&ctx, &mv, "m1").await?);

    // Refresh the materialized view and check that it's up to date again
    assert_eq!(
        refresh_materialized_listing_table(&ctx, "m1".into()).await?,
        // Only the Hive partition for 2024 should be refreshed,
        // since the row we added was in 2024.
        vec!["file:///m1/year=2024/".to_string()]
    );
    assert!(materialized_view_up_to_date(&ctx, &mv, "m1").await?);

    Ok(())
}

/// Check that the table's materialized data the same rows as its query.
async fn materialized_view_up_to_date(
    ctx: &TestContext,
    mv: &MaterializedListingTable,
    table_name: impl Into<TableReference>,
) -> Result<bool> {
    let table_name = table_name.into();
    // Using anti-joins, verify A ⊆ B and B ⊆ A (therefore A = B)
    for join_type in [JoinType::LeftAnti, JoinType::RightAnti] {
        let num_rows_not_matching = ctx
            .sql(&format!("SELECT * FROM {table_name}"))
            .await?
            .join(
                ctx.execute_logical_plan(mv.query.clone()).await?,
                join_type,
                &["count", "year"],
                &["count", "year"],
                None,
            )?
            .count()
            .await?;
        if num_rows_not_matching != 0 {
            return Ok(false);
        }
    }

    Ok(true)
}

impl MaterializedListingTable {
    fn try_new(config: MaterializedListingConfig) -> Result<Self, DataFusionError> {
        let schema = config.query.schema().as_arrow();
        let (partition_indices, file_indices): (Vec<usize>, Vec<usize>) = schema
            .fields()
            .iter()
            .enumerate()
            .partition_map(|(i, field)| {
                if config
                    .options
                    .as_ref()
                    .is_some_and(|opts| opts.table_partition_cols.contains(field.name()))
                {
                    Either::Left(i)
                } else {
                    Either::Right(i)
                }
            });

        let file_schema = schema.project(&file_indices)?;

        // Rewrite the query to have the partition columns at the end.
        // It's convention for Hive-partitioned tables to have the partition columns at the end.
        let normalizing_projection = file_indices
            .iter()
            .copied()
            .chain(partition_indices.iter().copied())
            .collect_vec();

        let normalized_query = LogicalPlanBuilder::new(config.query.clone())
            .select(normalizing_projection)?
            .build()?;
        let normalized_schema = Arc::new(normalized_query.schema().as_arrow().clone());

        let table_partition_cols = schema
            .project(&partition_indices)?
            .fields
            .into_iter()
            .map(|f| (f.name().clone(), f.data_type().clone()))
            .collect_vec();

        let options = config.options.map(|opts| ListingOptions {
            file_extension: opts.file_extension,
            format: opts.format,
            table_partition_cols,
            file_sort_order: opts.file_sort_order,
            output_partitioning: None,
        });

        let mut listing_table_config = ListingTableConfig::new(config.table_path);
        if let Some(options) = options {
            listing_table_config = listing_table_config.with_listing_options(options);
        }
        listing_table_config = listing_table_config.with_schema(Arc::new(file_schema));
        Ok(MaterializedListingTable {
            inner: ListingTable::try_new(listing_table_config)?,
            query: normalized_query,
            schema: normalized_schema,
        })
    }
}

/// Attempt to refresh the data in this materialized view.
async fn refresh_materialized_listing_table(
    ctx: &TestContext,
    table_name: TableReference,
) -> Result<Vec<String>> {
    let stale_targets = ctx
        .sql(&format!(
            "SELECT target FROM stale_files('{table_name}') WHERE is_stale ORDER BY target"
        ))
        .await?
        .collect()
        .await?;

    let batches = concat_batches(&stale_targets[0].schema(), &stale_targets)?;
    let targets = batches
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .into_iter()
        .flatten()
        .collect_vec();

    let table = ctx.table_provider(table_name.clone()).await?;

    for target in &targets {
        refresh_mv_target(ctx, table.downcast_ref().unwrap(), target).await?;
    }

    if ctx
        .sql(&format!(
            "SELECT target FROM stale_files('{table_name}') WHERE is_stale"
        ))
        .await?
        .count()
        .await?
        != 0
    {
        bail!("Expected no stale targets after materialization");
    }

    Ok(targets.iter().map(|s| s.to_string()).collect())
}

/// Refresh a particular target directory for a materialized view.
///
/// More robust implementations should perform this atomically.
/// For the sake of ease, we just delete the data then use the `ExecutionPlan::insert_into` API.
async fn refresh_mv_target(
    ctx: &TestContext,
    table: &MaterializedListingTable,
    target: &str,
) -> Result<()> {
    let url = ListingTableUrl::parse(target)?;
    let store = ctx.state().runtime_env().object_store(url.object_store())?;

    // Delete all of the data in this directory
    store
        .delete_stream(
            store
                .list(Some(url.prefix()))
                .map_ok(|meta| meta.location)
                .boxed(),
        )
        .try_collect::<Vec<_>>()
        .await?;

    // Insert fresh data
    let writer_plan = table
        .insert_into(
            &ctx.state(),
            ctx.execute_logical_plan(table.job_for_target(url)?)
                .await?
                .create_physical_plan()
                .await?,
            InsertOp::Append,
        )
        .await?;

    pretty::print_batches(&collect(writer_plan, ctx.task_ctx()).await?)?;

    Ok(())
}

impl MaterializedListingTable {
    /// Returns a query in the form of a logical plan, with placeholder parameters corresponding to the
    /// partition columns of this table.
    /// Data for a single partition can be generated by executing this query with the partition values as parameters.
    fn job_for_partition(&self) -> Result<LogicalPlan, DataFusionError> {
        use datafusion::prelude::*;
        let part_cols = self.partition_columns();

        LogicalPlanBuilder::new(self.query.clone())
            .filter(
                part_cols
                    .iter()
                    .enumerate()
                    .map(|(i, pc)| col(pc).eq(placeholder(format!("${}", i + 1))))
                    .fold(lit(true), |a, b| a.and(b)),
            )?
            .sort(self.inner.options().file_sort_order[0].clone())?
            .build()
    }

    /// Extracts the partition columns from the target URL and returns a query that can be executed
    /// to regenerate the data for this target directory.
    fn job_for_target(&self, target: ListingTableUrl) -> Result<LogicalPlan, DataFusionError> {
        let partition_columns_with_data_types = self.inner.options().table_partition_cols.clone();

        self.job_for_partition()?
            .with_param_values(ParamValues::List(parse_partition_values(
                target.prefix(),
                &partition_columns_with_data_types,
            )?))
    }
}

#[async_trait::async_trait]
impl TableProvider for MaterializedListingTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn constraints(&self) -> Option<&Constraints> {
        self.inner.constraints()
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    fn get_table_definition(&self) -> Option<&str> {
        self.inner.get_table_definition()
    }

    fn get_logical_plan(&self) -> Option<Cow<'_, LogicalPlan>> {
        // We _could_ return the LogicalPlan here,
        // but it will cause this table to be treated like a regular view
        // and the materialized results will not be used.
        None
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.inner.get_column_default(column)
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>, DataFusionError> {
        self.inner.scan(state, projection, filters, limit).await
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>, DataFusionError> {
        self.inner.supports_filters_pushdown(filters)
    }

    fn statistics(&self) -> Option<Statistics> {
        self.inner.statistics()
    }

    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>, DataFusionError> {
        self.inner.insert_into(state, input, insert_op).await
    }
}

/// Parse partition column values from an object path.
fn parse_partition_values(
    path: &ObjectPath,
    partition_columns: &[(String, DataType)],
) -> Result<Vec<ScalarAndMetadata>, DataFusionError> {
    let parts = path.parts().map(|part| part.to_owned()).collect::<Vec<_>>();

    let pairs = parts
        .iter()
        .filter_map(|part| part.as_ref().split_once('='))
        .collect::<HashMap<_, _>>();

    let partition_values = partition_columns
        .iter()
        .map(|(column, datatype)| {
            let value = pairs.get(column.as_str()).copied().map(String::from);
            ScalarAndMetadata::from(ScalarValue::Utf8(value)).cast_storage_to(datatype)
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(partition_values)
}
