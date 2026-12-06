//! Seq2seq playground tasks + word vocabulary.
//!
//! Translation ru→en is the canonical attention demo: cross-attention learns
//! the word alignment between the two languages. The sentences are plain ones
//! — someone sleeps, runs, sees or likes something — and the two languages
//! differ the way they really do: Russian has no articles and moves an adverb
//! of manner around the verb, while English word order is fixed. So the
//! learned alignment is no trivial diagonal.

use rand::Rng;

use crate::config::TransformerConfig;

// Adjectives are masculine, so the nouns are too.
pub const NOUNS_RU: &[&str] = &["кот", "пёс", "тигр", "дом", "ключ", "стол"];
pub const ADJS_RU: &[&str] = &["красный", "синий", "быстрый", "тихий", "старый", "маленький"];
pub const VERBS_RU: &[&str] = &["спит", "бежит", "видит", "любит"];
pub const ADVERBS_RU: &[&str] = &["тихо", "быстро", "медленно", "часто"];
/// The English article, and the full stop that ends every sentence.
const FUNCTION_TOKENS: &[&str] = &["the", "."];

const NOUN_BASE: usize = 0;
const ADJ_BASE: usize = NOUN_BASE + NOUNS_RU.len();
const VERB_BASE: usize = ADJ_BASE + ADJS_RU.len();
const ADVERB_BASE: usize = VERB_BASE + VERBS_RU.len();
const WORDS: usize = ADVERB_BASE + ADVERBS_RU.len();
/// Russian-side ids share the English word index: `id < EN_BASE` is Russian,
/// `id >= EN_BASE` is its English counterpart.
pub const EN_BASE: usize = WORDS;
/// Total data vocabulary (Russian + English words, the article, the full stop).
pub const VOCAB: usize = 2 * WORDS + FUNCTION_TOKENS.len();

const ARTICLE: usize = 2 * WORDS;
const PERIOD: usize = ARTICLE + 1;

/// The first so many nouns are living beings: only they act, the rest are
/// only seen or liked.
pub const ANIMATE_NOUNS: usize = 3;
/// Verbs from this offset on take an object.
const TRANSITIVE_FROM: usize = 2;
/// Share of sentences whose verb takes an object.
const TRANSITIVE_SHARE: f64 = 0.6;
/// Share of noun phrases that carry an adjective.
const WITH_ADJECTIVE: f64 = 0.6;
/// Share of sentences that get an adverb.
const WITH_ADVERB: f64 = 0.6;
/// Adjectives a thing can carry: `быстрый дом` and `тихий стол` are not things one says.
const THING_ADJECTIVES: &[&str] = &["красный", "синий", "старый", "маленький"];
/// The adverbs a verb goes with: `медленно видит` and `часто любит` are not said either.
const ADVERBS_BY_VERB: [&[&str]; 4] = [
    &["тихо", "часто"],
    &["быстро", "медленно", "часто"],
    &["часто"],
    &[],
];
const _: () = assert!(ADVERBS_BY_VERB.len() == VERBS_RU.len());
/// `часто` closes the adverb list; the ones before it are of manner.
const OFTEN: usize = ADVERB_BASE + ADVERBS_RU.len() - 1;

fn en(id: usize) -> usize {
    EN_BASE + id
}

fn en_label(ru: &str) -> &'static str {
    match ru {
        "кот" => "cat",
        "пёс" => "dog",
        "дом" => "house",
        "ключ" => "key",
        "тигр" => "tiger",
        "стол" => "table",
        "красный" => "red",
        "синий" => "blue",
        "быстрый" => "fast",
        "тихий" => "quiet",
        "старый" => "old",
        "маленький" => "small",
        "спит" => "sleeps",
        "бежит" => "runs",
        "видит" => "sees",
        "любит" => "likes",
        "тихо" => "quietly",
        "быстро" => "quickly",
        "медленно" => "slowly",
        "часто" => "often",
        _ => unreachable!("unknown ru word"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TransformerTask {
    Translate,
    Reverse,
}

impl TransformerTask {
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "translate" => Some(Self::Translate),
            "reverse" => Some(Self::Reverse),
            _ => None,
        }
    }

    pub fn id(&self) -> &'static str {
        match self {
            Self::Translate => "translate",
            Self::Reverse => "reverse",
        }
    }
}

#[derive(Debug)]
pub struct Sample {
    pub input: Vec<usize>,
    pub target: Vec<usize>,
}

/// `["кот","пёс",…,"cat","dog",…,"the",".","<s>","</s>"]` — labels indexed by token id.
pub fn vocab_labels() -> Vec<String> {
    let ru: Vec<&str> = NOUNS_RU
        .iter()
        .chain(ADJS_RU.iter())
        .chain(VERBS_RU.iter())
        .chain(ADVERBS_RU.iter())
        .copied()
        .collect();
    let mut labels: Vec<String> = ru.iter().map(|s| s.to_string()).collect();
    labels.extend(ru.iter().map(|s| en_label(s).to_string()));
    labels.extend(FUNCTION_TOKENS.iter().map(|s| s.to_string()));
    labels.push("<s>".to_string());
    labels.push("</s>".to_string());
    labels
}

fn pick<R: Rng>(rng: &mut R, words: &[&str], base: usize) -> usize {
    base + rng.gen_range(0..words.len())
}

fn id_of(vocabulary: &[&str], word: &str, base: usize) -> usize {
    base + vocabulary.iter().position(|&w| w == word).expect("word in vocabulary")
}

/// Noun phrase `[adj?, noun]`, the adjective first in both languages.
fn noun_phrase<R: Rng>(rng: &mut R, noun: usize, adjectives: &'static [&'static str]) -> Vec<usize> {
    let mut phrase = Vec::with_capacity(2);
    if rng.gen_bool(WITH_ADJECTIVE) {
        phrase.push(id_of(ADJS_RU, adjectives[rng.gen_range(0..adjectives.len())], ADJ_BASE));
    }
    phrase.push(noun);
    phrase
}

/// A sentence in its parts, the noun phrases in English word order.
struct Clause {
    subject: Vec<usize>,
    verb: usize,
    object: Option<Vec<usize>>,
    adverb: Option<usize>,
}

impl Clause {
    fn draw<R: Rng>(rng: &mut R) -> Self {
        let verb_index = if rng.gen_bool(TRANSITIVE_SHARE) {
            rng.gen_range(TRANSITIVE_FROM..VERBS_RU.len())
        } else {
            rng.gen_range(0..TRANSITIVE_FROM)
        };
        // A living being acts, on a thing if on anything: an animate object
        // would need another case in Russian.
        let subject_noun = pick(rng, &NOUNS_RU[..ANIMATE_NOUNS], NOUN_BASE);
        let object = (verb_index >= TRANSITIVE_FROM).then(|| {
            let noun = pick(rng, &NOUNS_RU[ANIMATE_NOUNS..], NOUN_BASE + ANIMATE_NOUNS);
            noun_phrase(rng, noun, THING_ADJECTIVES)
        });
        let adverbs = ADVERBS_BY_VERB[verb_index];
        let adverb = (!adverbs.is_empty() && rng.gen_bool(WITH_ADVERB))
            .then(|| id_of(ADVERBS_RU, adverbs[rng.gen_range(0..adverbs.len())], ADVERB_BASE));
        Self {
            subject: noun_phrase(rng, subject_noun, ADJS_RU),
            verb: VERB_BASE + verb_index,
            object,
            adverb,
        }
    }

    /// "The old tiger often sees the blue house."
    fn english(&self) -> Vec<usize> {
        let mut sentence = vec![ARTICLE];
        sentence.extend(self.subject.iter().map(|&word| en(word)));
        if self.adverb == Some(OFTEN) {
            sentence.push(en(OFTEN));
        }
        sentence.push(en(self.verb));
        if let Some(object) = &self.object {
            sentence.push(ARTICLE);
            sentence.extend(object.iter().map(|&word| en(word)));
        }
        // An adverb of manner closes the sentence.
        if let Some(adverb) = self.adverb.filter(|&adverb| adverb != OFTEN) {
            sentence.push(en(adverb));
        }
        sentence.push(PERIOD);
        sentence
    }

    /// "Старый тигр часто видит синий дом.", "Тихо спит красный кот."
    fn russian<R: Rng>(&self, rng: &mut R) -> Vec<usize> {
        let manner = self.adverb.filter(|&adverb| adverb != OFTEN);
        // An adverb of manner stands before the verb (0), after it (1), or at
        // the head of the sentence with the verb ahead of the subject (2);
        // `часто` keeps its place before the verb.
        let at = manner.map_or(0, |_| rng.gen_range(0..3));
        let mut sentence = Vec::new();
        if at == 2 {
            sentence.extend(manner);
        } else {
            sentence.extend(&self.subject);
        }
        if at == 0 {
            sentence.extend(self.adverb);
        }
        sentence.push(self.verb);
        if at == 2 {
            sentence.extend(&self.subject);
        }
        sentence.extend(self.object.iter().flatten());
        if at == 1 {
            sentence.extend(manner);
        }
        sentence.push(PERIOD);
        sentence
    }
}

fn translate_sentence<R: Rng>(rng: &mut R) -> Sample {
    let clause = Clause::draw(rng);
    Sample { input: clause.russian(rng), target: clause.english() }
}

fn reverse_sentence<R: Rng>(rng: &mut R) -> Sample {
    // The words of a sentence of the translation task from the last to the
    // first; the full stop stays where it belongs.
    let input = Clause::draw(rng).russian(rng);
    let mut target = input[..input.len() - 1].to_vec();
    target.reverse();
    target.push(PERIOD);
    Sample { input, target }
}

pub fn sample_sequence<R: Rng>(
    task: TransformerTask,
    _config: &TransformerConfig,
    rng: &mut R,
) -> Sample {
    match task {
        TransformerTask::Translate => translate_sentence(rng),
        TransformerTask::Reverse => reverse_sentence(rng),
    }
}
