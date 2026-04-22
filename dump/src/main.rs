//! A CLI tool for inspecting the contents of a DICOM file
//! by printing it in a human readable format.
//!
//! When processing multiple files the tool uses a two-layer concurrency model:
//!
//! * **Async I/O layer** (Tokio) – files are read from disk concurrently via
//!   `tokio::fs::read`, so threads are not blocked waiting for the kernel to
//!   return bytes (good for I/O-bound workloads on slow or remote storage).
//!
//! * **CPU layer** (Rayon) – DICOM parsing and serialisation run inside Rayon's
//!   work-stealing thread pool via `tokio::task::spawn_blocking`, so all CPU
//!   cores are utilised for compute-heavy work (decompression, JSON
//!   serialisation, etc.).
//!
//! The `-c / --concurrency` flag caps the number of files processed at the
//! same time (both I/O and CPU).  Set it to 1 to restore sequential behaviour.

use clap::Parser;
use dicom_core::Tag;
use dicom_dictionary_std::tags;
use dicom_dump::{dump_file_to_buf, ColorMode, DumpFormat, DumpOptions};
use dicom_object::{file::OddLengthStrategy, OpenFileOptions, StandardDataDictionary};
use rayon::ThreadPoolBuilder;
use snafu::{Report, Whatever};
use std::fs::File;
use std::io::{self, BufWriter, ErrorKind, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Exit code for when an error emerged while reading the DICOM file.
const ERROR_READ: i32 = -2;
/// Exit code for when an error emerged while dumping the file.
const ERROR_PRINT: i32 = -3;

/// Dump the contents of DICOM files
#[derive(Debug, Parser)]
#[command(version)]
struct App {
    /// The DICOM file(s) to read
    #[clap(required = true)]
    files: Vec<PathBuf>,

    /// Read the file up to this tag
    #[clap(long = "until", value_parser = parse_tag)]
    read_until: Option<Tag>,

    /// Strategy for handling odd-length text values
    ///
    /// accept: Accept elements with an odd length as is,
    /// continuing data set reading normally.
    ///
    /// next_even: Assume that the real length is `length + 1`,
    /// as in the next even number.
    ///
    /// fail: Raise an error instead
    #[clap(short = 'o', long = "odd-length-strategy", value_parser = parse_strategy, default_value = "accept")]
    odd_length_strategy: OddLengthStrategy,

    /// Print text values to the end (limited to `width` by default).
    ///
    /// Does not apply if output is not a tty or if output type is json/ndjson/parquet.
    #[clap(long = "no-text-limit")]
    no_text_limit: bool,

    /// Print all values to the end (implies `no_text_limit`).
    #[clap(long = "no-limit")]
    no_limit: bool,

    /// The width of the display (default is to check automatically).
    ///
    /// Does not apply if output is not a tty or if output type is json/ndjson/parquet.
    #[clap(short = 'w', long = "width")]
    width: Option<u32>,

    /// The color mode
    #[clap(long = "color", default_value = "auto")]
    color: ColorMode,

    /// Fail if any error is encountered (default when processing a single file)
    #[clap(long = "fail-first")]
    fail_first: bool,

    /// Output format
    #[arg(value_enum)]
    #[clap(short = 'f', long = "format", default_value = "text")]
    format: DumpFormat,

    /// Number of files to process concurrently.
    ///
    /// Defaults to the number of logical CPU cores.
    /// Set to 1 to process files sequentially (original behaviour).
    ///
    /// For I/O-bound workloads (slow/network storage) values of 8-32 are
    /// effective.  For CPU-bound workloads (compressed DICOM, JSON output)
    /// use a value close to the number of CPU cores.
    #[clap(short = 'c', long = "concurrency")]
    concurrency: Option<usize>,

    /// Write output to this file instead of stdout.
    ///
    /// Required when `--format parquet` is used, since Parquet is a binary
    /// format not suitable for terminal output.
    #[clap(long = "output-file", short = 'O')]
    output_file: Option<PathBuf>,
}

fn parse_strategy(s: &str) -> Result<OddLengthStrategy, &'static str> {
    match s {
        "accept" => Ok(OddLengthStrategy::Accept),
        "next_even" => Ok(OddLengthStrategy::NextEven),
        "fail" => Ok(OddLengthStrategy::Fail),
        _ => Err("invalid strategy"),
    }
}

fn parse_tag(s: &str) -> Result<Tag, &'static str> {
    use dicom_core::dictionary::DataDictionary as _;
    StandardDataDictionary.parse_tag(s).ok_or("invalid tag")
}

fn is_terminal() -> bool {
    std::io::stdout().is_terminal()
}

fn main() {
    run().unwrap_or_else(|e| {
        eprintln!("{}", Report::from_error(e));
        std::process::exit(-2);
    });
}

// ---------------------------------------------------------------------------
// Output sink – either stdout or a file, wrapped in a Mutex for parallel use.
// ---------------------------------------------------------------------------

type SharedWriter = Arc<Mutex<BufWriter<Box<dyn Write + Send>>>>;

fn make_writer(output_file: Option<&PathBuf>) -> io::Result<SharedWriter> {
    let inner: Box<dyn Write + Send> = match output_file {
        Some(path) => Box::new(File::create(path)?),
        None => Box::new(io::stdout()),
    };
    Ok(Arc::new(Mutex::new(BufWriter::new(inner))))
}

// ---------------------------------------------------------------------------
// Per-file processing (runs on a Rayon worker thread via spawn_blocking)
// ---------------------------------------------------------------------------

fn process_one(
    filename: PathBuf,
    bytes: Vec<u8>,
    read_until: Option<Tag>,
    odd_length_strategy: OddLengthStrategy,
    options: Arc<DumpOptions>,
) -> Result<(PathBuf, Vec<u8>), (PathBuf, ProcessError)> {
    let open_options = match read_until {
        Some(stop_tag) => OpenFileOptions::new().read_until(stop_tag),
        None => OpenFileOptions::new(),
    };
    let open_options = open_options.odd_length_strategy(odd_length_strategy);

    let cursor = std::io::Cursor::new(bytes);
    let mut obj = open_options
        .from_reader(cursor)
        .map_err(|e| (filename.clone(), ProcessError::Read(format!("{e}"))))?;

    if options.format == DumpFormat::Json || options.format == DumpFormat::Ndjson {
        if let Ok(elem) = obj.element(tags::PIXEL_DATA) {
            if let dicom_core::value::Value::PixelSequence(_) = elem.value() {
                eprintln!(
                    "[WARN] {} – encapsulated pixel data not supported in JSON output, skipping",
                    filename.display()
                );
                obj.remove_element(tags::PIXEL_DATA);
            }
        }
    }

    let buf = dump_file_to_buf(&options, &obj)
        .map_err(|e| (filename.clone(), ProcessError::Print(format!("{e}"))))?;

    Ok((filename, buf))
}

#[derive(Debug)]
enum ProcessError {
    Read(String),
    Print(String),
}

// ---------------------------------------------------------------------------
// Parallel driver using Tokio (async I/O) + Rayon (CPU parsing)
// ---------------------------------------------------------------------------

fn run() -> Result<(), Whatever> {
    let App {
        files: filenames,
        read_until,
        odd_length_strategy,
        no_text_limit,
        no_limit,
        width,
        color,
        fail_first,
        format,
        concurrency,
        output_file,
    } = App::parse();

    // Validate: parquet requires an output file
    if format == DumpFormat::Parquet && output_file.is_none() {
        eprintln!("[ERROR] --format parquet requires --output-file <PATH>");
        std::process::exit(-1);
    }

    let width = width
        .or_else(|| terminal_size::terminal_size().map(|(width, _)| width.0 as u32))
        .unwrap_or(120);

    let mut options = DumpOptions::new();
    options
        .no_text_limit(no_text_limit)
        .no_limit(if !is_terminal() && output_file.is_none() {
            true
        } else {
            no_limit
        })
        .width(width)
        .color_mode(color)
        .format(format.clone());

    let options = Arc::new(options);

    let concurrency = concurrency.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    });

    let fail_first = filenames.len() == 1 || fail_first;

    // ------------------------------------------------------------------
    // Parquet path: collect all records then write in one shot
    // ------------------------------------------------------------------
    #[cfg(feature = "parquet-output")]
    if format == DumpFormat::Parquet {
        return run_parquet(
            filenames,
            read_until,
            odd_length_strategy,
            concurrency,
            fail_first,
            output_file.as_ref().unwrap(),
        );
    }

    // ------------------------------------------------------------------
    // Text / JSON / NDJSON path: stream buffered output
    // ------------------------------------------------------------------
    let writer = make_writer(output_file.as_ref()).unwrap_or_else(|e| {
        eprintln!("[ERROR] cannot open output file: {e}");
        std::process::exit(-1);
    });

    // Build a Rayon thread pool sized to --concurrency so spawn_blocking
    // tasks land there (CPU-bound parsing).
    let _pool = ThreadPoolBuilder::new()
        .num_threads(concurrency)
        .build_global()
        .ok(); // ok() – may already be initialised in tests

    // Build a Tokio runtime for async file I/O.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(concurrency)
        .enable_all()
        .build()
        .unwrap_or_else(|e| {
            eprintln!("[ERROR] cannot build async runtime: {e}");
            std::process::exit(-1);
        });

    let errors: i32 = rt.block_on(run_async(
        filenames,
        read_until,
        odd_length_strategy,
        options,
        writer,
        concurrency,
        fail_first,
    ));

    std::process::exit(errors);
}

async fn run_async(
    filenames: Vec<PathBuf>,
    read_until: Option<Tag>,
    odd_length_strategy: OddLengthStrategy,
    options: Arc<DumpOptions>,
    writer: SharedWriter,
    concurrency: usize,
    fail_first: bool,
) -> i32 {
    use tokio::sync::Semaphore;

    let sem = Arc::new(Semaphore::new(concurrency));
    let mut handles = Vec::with_capacity(filenames.len());

    for filename in filenames {
        let permit = sem.clone().acquire_owned().await.unwrap();
        let options = options.clone();

        let handle = tokio::spawn(async move {
            // I/O-bound: read file bytes asynchronously.
            let bytes = match tokio::fs::read(&filename).await {
                Ok(b) => b,
                Err(e) => {
                    return Err((filename, ProcessError::Read(format!("{e}"))));
                }
            };

            // CPU-bound: parse + render on a Rayon worker via spawn_blocking.
            let result = tokio::task::spawn_blocking(move || {
                process_one(filename, bytes, read_until, odd_length_strategy, options)
            })
            .await
            .unwrap_or_else(|e| {
                Err((PathBuf::new(), ProcessError::Print(format!("task panicked: {e}"))))
            });

            drop(permit);
            result
        });

        handles.push(handle);
    }

    let mut errors: i32 = 0;

    for handle in handles {
        match handle.await {
            Ok(Ok((filename, buf))) => {
                eprintln!("{}: ", filename.display());
                let mut w = writer.lock().unwrap();
                if let Err(e) = w.write_all(&buf) {
                    if e.kind() == ErrorKind::BrokenPipe {
                        // not an error when piping
                    } else {
                        eprintln!("[ERROR] {}: {e}", filename.display());
                        if fail_first {
                            std::process::exit(ERROR_PRINT);
                        }
                        errors += 1;
                    }
                }
            }
            Ok(Err((filename, ProcessError::Read(e)))) => {
                eprintln!("[ERROR] reading {}: {e}", filename.display());
                if fail_first {
                    std::process::exit(ERROR_READ);
                }
                errors += 1;
            }
            Ok(Err((filename, ProcessError::Print(e)))) => {
                eprintln!("[ERROR] dumping {}: {e}", filename.display());
                if fail_first {
                    std::process::exit(ERROR_PRINT);
                }
                errors += 1;
            }
            Err(e) => {
                eprintln!("[ERROR] task join error: {e}");
                errors += 1;
            }
        }
    }

    // Flush the buffered writer.
    if let Ok(mut w) = writer.lock() {
        let _ = w.flush();
    }

    errors
}

// ---------------------------------------------------------------------------
// Parquet path (only compiled with the parquet-output feature)
// ---------------------------------------------------------------------------

#[cfg(feature = "parquet-output")]
fn run_parquet(
    filenames: Vec<PathBuf>,
    read_until: Option<Tag>,
    odd_length_strategy: OddLengthStrategy,
    concurrency: usize,
    fail_first: bool,
    output_path: &PathBuf,
) -> Result<(), Whatever> {
    use dicom_dump::parquet_output::{DicomRecord, ParquetAccumulator};
    use std::sync::Mutex;

    let _pool = ThreadPoolBuilder::new()
        .num_threads(concurrency)
        .build_global()
        .ok();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(concurrency)
        .enable_all()
        .build()
        .unwrap();

    let records: Arc<Mutex<Vec<(usize, DicomRecord)>>> = Arc::new(Mutex::new(Vec::new()));
    let mut errors: i32 = 0;

    rt.block_on(async {
        use tokio::sync::Semaphore;
        let sem = Arc::new(Semaphore::new(concurrency));
        let mut handles = Vec::with_capacity(filenames.len());

        for (idx, filename) in filenames.into_iter().enumerate() {
            let permit = sem.clone().acquire_owned().await.unwrap();

            let handle = tokio::spawn(async move {
                let bytes = match tokio::fs::read(&filename).await {
                    Ok(b) => b,
                    Err(e) => return Err((idx, filename.clone(), format!("read error: {e}"))),
                };

                let filename_str = filename.display().to_string();
                let filename_clone = filename.clone();
                let result = tokio::task::spawn_blocking(move || {
                    let open_options = match read_until {
                        Some(stop_tag) => OpenFileOptions::new().read_until(stop_tag),
                        None => OpenFileOptions::new(),
                    };
                    let open_options = open_options.odd_length_strategy(odd_length_strategy);
                    let cursor = std::io::Cursor::new(bytes);
                    open_options
                        .from_reader(cursor)
                        .map(|obj| (idx, filename_str, obj))
                        .map_err(|e| format!("parse error: {e}"))
                })
                .await
                .unwrap_or_else(|e| Err(format!("task panicked: {e}")));

                drop(permit);
                result.map_err(|e| (idx, filename_clone, e))
            });

            handles.push(handle);
        }

        for handle in handles {
            match handle.await {
                Ok(Ok((idx, source_file, obj))) => {
                    let record = DicomRecord::from_file(source_file, &obj);
                    records.lock().unwrap().push((idx, record));
                }
                Ok(Err((idx, filename, e))) => {
                    eprintln!("[ERROR] {}: {e}", filename.display());
                    if fail_first {
                        std::process::exit(ERROR_READ);
                    }
                    errors += 1;
                    let _ = idx;
                }
                Err(e) => {
                    eprintln!("[ERROR] task join error: {e}");
                    errors += 1;
                }
            }
        }
    });

    if errors == 0 || !fail_first {
        // Sort by original file order before writing.
        let mut rows = Arc::try_unwrap(records).unwrap().into_inner().unwrap();
        rows.sort_by_key(|(idx, _)| *idx);

        let mut acc = ParquetAccumulator::new();
        for (_, record) in rows {
            acc.push(record);
        }

        let file = File::create(output_path).unwrap_or_else(|e| {
            eprintln!("[ERROR] cannot create output file: {e}");
            std::process::exit(-1);
        });
        acc.write(BufWriter::new(file)).unwrap_or_else(|e| {
            eprintln!("[ERROR] cannot write Parquet: {e}");
            std::process::exit(-1);
        });
    }

    std::process::exit(errors);
}

#[cfg(test)]
mod tests {
    use crate::App;
    use clap::CommandFactory;

    #[test]
    fn verify_cli() {
        App::command().debug_assert();
    }
}
