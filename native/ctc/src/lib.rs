//! Shared CTC prefix search. The final class is blank, including for small test vocabularies.
use numpy::{PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

const WIDTH: usize = 10;
const NONE: usize = usize::MAX;

#[derive(Default)]
struct Prefix {
    text: Vec<usize>,
    blank: f64,
    label: f64,
}

#[derive(Clone, Copy)]
struct Candidate {
    parent: usize,
    append: usize,
    blank: f64,
    label: f64,
}

impl Candidate {
    fn score(self) -> f64 {
        self.blank + self.label
    }
}

// Equal scores occur often on blank frames. Match the Apple libc++ partial_sort
// tie order used by the C++ baseline: min-heap, left child first, Floyd removal.
fn smaller_child(heap: &[Candidate], i: usize) -> usize {
    let left = 2 * i + 1;
    left + usize::from(left + 1 < heap.len() && heap[left + 1].score() < heap[left].score())
}

fn sift(heap: &mut [Candidate], mut i: usize) {
    while i < heap.len() / 2 {
        let child = smaller_child(heap, i);
        if heap[child].score() > heap[i].score() {
            break;
        }
        heap.swap(i, child);
        i = child;
    }
}

fn best_paths(options: &mut [Candidate]) -> &[Candidate] {
    let (heap, rest) = options.split_at_mut(WIDTH.min(options.len()));
    for i in (0..heap.len() / 2).rev() {
        sift(heap, i);
    }
    for &candidate in rest.iter() {
        if candidate.score() > heap[0].score() {
            heap[0] = candidate;
            sift(heap, 0);
        }
    }
    for end in (1..heap.len()).rev() {
        let mut i = 0;
        while 2 * i < end {
            let child = smaller_child(&heap[..=end], i);
            heap.swap(i, child);
            i = child;
        }
        if i != end {
            heap.swap(i, end);
            while i > 0 && heap[(i - 1) / 2].score() > heap[i].score() {
                heap.swap((i - 1) / 2, i);
                i = (i - 1) / 2;
            }
        }
    }
    heap
}

// Only a repeated last symbol can have a lower prefix multiplier. Existing
// children are merged separately, even when their symbol falls below this cut.
fn best_symbols(probs: &[f32]) -> [usize; WIDTH + 1] {
    let mut best = [NONE; WIDTH + 1];
    let mut threshold = f32::NEG_INFINITY;
    for (index, &p) in probs.iter().enumerate() {
        if p <= threshold {
            continue;
        }
        let mut k = WIDTH;
        while k > 0 && (best[k - 1] == NONE || p > probs[best[k - 1]]) {
            best[k] = best[k - 1];
            k -= 1;
        }
        best[k] = index;
        if best[WIDTH] != NONE {
            threshold = probs[best[WIDTH]];
        }
    }
    best
}

#[derive(Default)]
struct Scratch {
    current: [Prefix; WIDTH],
    next: [Prefix; WIDTH],
    options: Vec<Candidate>,
}

impl Scratch {
    fn search(&mut self, line: &[f32], classes: usize) -> &[Prefix] {
        let mut count = 1;
        self.current[0].text.clear();
        self.current[0].blank = 1.;
        self.current[0].label = 0.;
        for frame in line.chunks_exact(classes) {
            let prob = |c: usize| f64::from(frame[c]) + 1e-7;
            let symbols = best_symbols(&frame[..classes - 1]);
            let beam = &self.current[..count];
            let options = &mut self.options;
            options.clear();
            for (parent, b) in beam.iter().enumerate() {
                options.push(Candidate {
                    parent,
                    append: NONE,
                    blank: (b.blank + b.label) * prob(classes - 1),
                    label: b.text.last().map_or(0., |&c| b.label * prob(c)),
                });
            }
            for (parent, b) in beam.iter().enumerate() {
                let extend = |c| {
                    let mass = if b.text.last() == Some(&c) {
                        b.blank
                    } else {
                        b.blank + b.label
                    };
                    mass * prob(c)
                };
                let mut choices = symbols;
                for (j, child) in beam.iter().enumerate() {
                    if child.text.len() == b.text.len() + 1 && child.text.starts_with(&b.text) {
                        let c = child.text[b.text.len()];
                        options[j].label += extend(c);
                        if let Some(slot) = choices.iter_mut().find(|v| **v == c) {
                            *slot = NONE;
                        }
                    }
                }
                for append in choices.into_iter().filter(|&c| c != NONE) {
                    options.push(Candidate {
                        parent,
                        append,
                        blank: 0.,
                        label: extend(append),
                    });
                }
            }
            let winners = best_paths(options);
            count = winners.len();
            let scale = winners[0].score();
            for (dst, path) in self.next.iter_mut().zip(winners) {
                dst.text.clone_from(&beam[path.parent].text);
                if path.append != NONE {
                    dst.text.push(path.append);
                }
                dst.blank = path.blank / scale;
                dst.label = path.label / scale;
            }
            std::mem::swap(&mut self.current, &mut self.next);
        }
        &self.current[..count]
    }
}

impl Prefix {
    fn render(&self, vocab: &[String]) -> String {
        self.text.iter().map(|&i| vocab[i].as_str()).collect()
    }
}

type Signals = (f64, f64, Vec<(String, f64)>);

#[pyclass(frozen)]
struct Decoder {
    vocab: Vec<String>,
    pool: Option<ThreadPool>,
}

#[pymethods]
impl Decoder {
    #[new]
    fn new(vocab: Vec<String>, threads: usize) -> PyResult<Self> {
        if vocab.len() < 2 || !(1..=64).contains(&threads) {
            return Err(PyValueError::new_err(
                "need at least two classes and 1..64 threads",
            ));
        }
        let pool = if threads == 1 {
            None
        } else {
            Some(
                ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )
        };
        Ok(Self { vocab, pool })
    }

    fn decode(&self, probs: PyReadonlyArray3<'_, f32>) -> PyResult<Vec<String>> {
        self.batch(probs, None, |_, paths| paths[0].render(&self.vocab))
    }

    #[pyo3(signature = (probs, lengths=None))]
    fn analyze(
        &self,
        probs: PyReadonlyArray3<'_, f32>,
        lengths: Option<Vec<usize>>,
    ) -> PyResult<Vec<Signals>> {
        self.batch(probs, lengths, |line, paths| {
            // Shannon entropy in bits over the original softmax, including blank.
            // Do not use the search's epsilon-smoothed scores here.
            let mut total = 0.0;
            let mut peak = 0.0_f64;
            for frame in line.chunks_exact(self.vocab.len()) {
                let mut h = 0.0;
                for &p in frame {
                    if p > 0.0 {
                        let p = f64::from(p);
                        h -= p * p.log2();
                    }
                }
                total += h;
                peak = peak.max(h);
            }
            // Each frame was rescaled by the winning prefix mass. These are
            // ratios to the winner, not probabilities of transcript correctness.
            let mut seen = Vec::new();
            for path in paths {
                let score = path.blank + path.label;
                if score <= 0.0 {
                    continue;
                }
                let text = path.render(&self.vocab);
                if !seen.iter().any(|(s, _)| s == &text) {
                    seen.push((text, score));
                }
            }
            (total / (line.len() / self.vocab.len()) as f64, peak, seen)
        })
    }
}

impl Decoder {
    fn batch<T: Send>(
        &self,
        probs: PyReadonlyArray3<'_, f32>,
        lengths: Option<Vec<usize>>,
        output: impl Fn(&[f32], &[Prefix]) -> T + Sync,
    ) -> PyResult<Vec<T>> {
        let shape = probs.shape();
        if shape[2] != self.vocab.len() || shape[1] == 0 || !probs.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "expected contiguous [batch, steps, vocabulary] probabilities",
            ));
        }
        let lengths = lengths.unwrap_or_else(|| vec![shape[1]; shape[0]]);
        if lengths.len() != shape[0] || lengths.iter().any(|&n| n == 0 || n > shape[1]) {
            return Err(PyValueError::new_err(
                "expected one valid frame count per line",
            ));
        }
        let classes = self.vocab.len();
        let stride = shape[1]
            .checked_mul(classes)
            .ok_or_else(|| PyValueError::new_err("invalid shape"))?;
        let values = probs.as_slice()?;
        let run = |scratch: &mut Scratch, i: usize| {
            let start = i * stride;
            let line = &values[start..start + lengths[i] * classes];
            output(line, scratch.search(line, classes))
        };
        Ok(match &self.pool {
            None => {
                let mut scratch = Scratch::default();
                (0..lengths.len()).map(|i| run(&mut scratch, i)).collect()
            }
            Some(pool) => pool.install(|| {
                (0..lengths.len())
                    .into_par_iter()
                    .map_init(Scratch::default, run)
                    .collect()
            }),
        })
    }
}

#[pymodule]
fn eynollah_ctc(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Decoder>()
}
