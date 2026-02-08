use anyhow::{Context, Result};
use arrow_array::{
    FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, StringArray, cast::AsArray,
};
use arrow_schema::{DataType, Field, Schema};
use fastembed::TextEmbedding;
use futures::StreamExt;
use lancedb::{
    connect,
    query::{ExecutableQuery, QueryBase},
};
use std::sync::Arc; // Needed for .next() on results

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).context("Usage: <mode: index|search> <data>")?;

    // Setup model once
    let mut model = TextEmbedding::try_new(Default::default())?;
    let db = connect("./lancedb_data").execute().await?;

    match mode.as_str() {
        "index" => {
            let file_path = args.get(2).context("Provide a file path to index")?;
            index_file(&db, &mut model, file_path).await?;
        }
        "search" => {
            let query = args.get(2).context("Provide a search query")?;
            search_query(&db, &mut model, query).await?;
        }
        _ => println!("Unknown mode. Use 'index' or 'search'."),
    }

    Ok(())
}

/// Function to handle indexing a file
async fn index_file(db: &lancedb::Connection, model: &mut TextEmbedding, path: &str) -> Result<()> {
    let content = std::fs::read_to_string(path).context("Failed to read file")?;
    let chunks: Vec<&str> = content
        .split("\n\n")
        .filter(|s| !s.trim().is_empty())
        .collect();

    println!("Generating embedding for: {}...", path);
    let embeddings = model.embed(chunks.clone(), None)?;

    let vector = embeddings[0].clone();
    let dim = vector.len() as i32;

    let schema = Arc::new(Schema::new(vec![
        Field::new("path", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            true,
        ),
    ]));

    let path_array = StringArray::from(vec![path; chunks.len()]);
    let text_array = StringArray::from(chunks);

    // Flatten embeddings for Arrow
    let flat_vectors: Vec<f32> = embeddings.into_iter().flatten().collect();
    let scalar_buffer = Float32Array::from(flat_vectors);

    let vector_array = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        dim,
        Arc::new(scalar_buffer),
        None, // No nulls
    )?;

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(path_array),
            Arc::new(text_array),
            Arc::new(vector_array),
        ],
    )?;

    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
    let table_name = "documents";

    match db.open_table(table_name).execute().await {
        Ok(table) => {
            println!("Table exists. Appending {} new chunks...", batch.num_rows());
            table.add(reader).execute().await?;
        }
        Err(_) => {
            println!("Table not found. Creating new table '{}'...", table_name);
            db.create_table(table_name, reader).execute().await?;
        }
    }

    println!("File indexed successfully.");
    Ok(())
}

/// Function to handle searching
async fn search_query(
    db: &lancedb::Connection,
    model: &mut TextEmbedding,
    query: &str,
) -> Result<()> {
    let table = db
        .open_table("documents")
        .execute()
        .await
        .context("Table not found. Index something first!")
        .unwrap();

    println!("Searching for: '{}'...", query);
    let query_embeddings = model.embed(vec![query], None)?;
    let query_vector = query_embeddings[0].clone();

    // Perform the vector search

    let mut stream = table
        .query()
        .limit(3)
        .nearest_to(query_vector)?
        .distance_type(lancedb::DistanceType::Cosine)
        .execute()
        .await?;

    println!("\nTop Results:");
    println!("----------------------------------");

    while let Some(batch_result) = stream.next().await {
        let batch = batch_result?;

        // Extract columns from the resulting RecordBatch
        let paths = batch
            .column_by_name("path")
            .context("no path col")?
            .as_string::<i32>();
        let texts = batch
            .column_by_name("text")
            .context("no text col")?
            .as_string::<i32>();

        // LanceDB adds a '_distance' column automatically in vector searches
        let distances = batch
            .column_by_name("_distance")
            .context("no dist col")?
            .as_primitive::<arrow_array::types::Float32Type>();

        for i in 0..batch.num_rows() {
            println!("Distance: {:.4}", distances.value(i));
            println!("File: {}", paths.value(i));
            println!(
                "Snippet: {}...",
                &texts.value(i).chars().take(100).collect::<String>()
            );
            println!("----------------------------------");
        }
    }

    Ok(())
}
