//! Sampled sentences must fit the model's position table, read as plain
//! sentences, and a translation must carry the same words from Russian into
//! English.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use rand::{rngs::StdRng, SeedableRng};
use transformer::config::TransformerConfig;
use transformer::tasks::{
    sample_sequence, vocab_labels, Sample, TransformerTask, ADJS_RU, ANIMATE_NOUNS, EN_BASE, NOUNS_RU,
    VERBS_RU, VOCAB,
};
use transformer::PlaygroundEngine;

const TASKS: [TransformerTask; 2] = [TransformerTask::Translate, TransformerTask::Reverse];

/// The article and the full stop close the vocabulary.
const ARTICLE: usize = VOCAB - 2;
const PERIOD: usize = VOCAB - 1;

fn samples(task: TransformerTask, count: usize) -> Vec<Sample> {
    let config = TransformerConfig::default();
    let mut rng = StdRng::seed_from_u64(7);
    (0..count)
        .map(|_| sample_sequence(task, &config, &mut rng))
        .collect()
}

/// The meaning behind a word token: the shared Russian/English word index.
fn meaning(token: usize) -> usize {
    if token >= EN_BASE { token - EN_BASE } else { token }
}

const ADJECTIVES: Range<usize> = NOUNS_RU.len()..NOUNS_RU.len() + ADJS_RU.len();
const VERBS: Range<usize> = NOUNS_RU.len() + ADJS_RU.len()..NOUNS_RU.len() + ADJS_RU.len() + VERBS_RU.len();
const ADVERBS: Range<usize> = NOUNS_RU.len() + ADJS_RU.len() + VERBS_RU.len()..EN_BASE;
/// `часто` closes the adverbs.
const OFTEN: usize = EN_BASE - 1;

/// The words of a sentence by meaning, the article and the full stop left out.
fn words(tokens: &[usize]) -> Vec<usize> {
    tokens.iter().copied().filter(|&t| t < 2 * EN_BASE).map(meaning).collect()
}

/// The noun phrase at the start of `tokens`: its adjectives, its noun and the rest.
fn take_phrase(tokens: &[usize]) -> (&[usize], usize, &[usize]) {
    let noun_at = tokens
        .iter()
        .position(|&t| meaning(t) < NOUNS_RU.len())
        .expect("a noun");
    let adjectives = &tokens[..noun_at];
    assert!(
        adjectives.iter().all(|&t| ADJECTIVES.contains(&meaning(t))),
        "an adjective before the noun: {tokens:?}"
    );
    (adjectives, meaning(tokens[noun_at]), &tokens[noun_at + 1..])
}

/// The English sentence taken apart: `the [adj] noun [often] verb [the [adj] noun] [adverb] .`
struct Parsed {
    subject: (Vec<usize>, usize),
    verb: usize,
    object: Option<(Vec<usize>, usize)>,
    adverb: Option<usize>,
}

/// Reads a sentence in that one order; anything else fails the test.
fn parse_english(target: &[usize]) -> Parsed {
    assert_eq!(target[0], ARTICLE, "an English sentence opens with the article: {target:?}");
    assert_eq!(target[target.len() - 1], PERIOD, "and ends with a full stop: {target:?}");
    let (adjectives, subject, rest) = take_phrase(&target[1..target.len() - 1]);
    // `часто` stands before the verb.
    let after_adverb = &rest[usize::from(rest.first().is_some_and(|&t| meaning(t) == OFTEN))..];
    let verb = meaning(*after_adverb.first().expect("a verb after the subject"));
    assert!(VERBS.contains(&verb), "a verb after the subject: {target:?}");
    let rest = &after_adverb[1..];
    // The object follows an article of its own.
    let (object, rest) = match rest.first() {
        Some(&ARTICLE) => {
            let (adjectives, noun, rest) = take_phrase(&rest[1..]);
            (Some((meanings(adjectives), noun)), rest)
        }
        _ => (None, rest),
    };
    // An adverb of manner closes the sentence.
    let adverb = rest
        .first()
        .filter(|&&t| ADVERBS.contains(&meaning(t)))
        .map(|&t| meaning(t));
    assert_eq!(rest.len(), usize::from(adverb.is_some()), "tokens after the adverb: {target:?}");
    Parsed { subject: (meanings(adjectives), subject), verb, object, adverb }
}

/// The adjectives of a phrase by meaning.
fn meanings(adjectives: &[usize]) -> Vec<usize> {
    adjectives.iter().map(|&t| meaning(t)).collect()
}

#[test]
fn samples_fit_the_position_table() {
    let config = TransformerConfig::default();
    for task in TASKS {
        for sample in samples(task, 5000) {
            // The encoder sees input + </s>; the decoder <s> + target + one decoded token.
            assert!(sample.input.len() + 1 <= config.max_len + 2, "{task:?} input too long");
            assert!(sample.target.len() + 2 <= config.max_len + 2, "{task:?} target too long");
        }
    }
}

#[test]
fn tokens_are_in_vocabulary() {
    for task in TASKS {
        for sample in samples(task, 5000) {
            for token in sample.input.iter().chain(&sample.target) {
                assert!(token < &VOCAB, "{task:?}: token {token} outside the vocabulary");
            }
        }
    }
}

#[test]
fn translation_keeps_the_same_words() {
    for sample in samples(TransformerTask::Translate, 5000) {
        // The article and the full stop are the English sentence's own.
        let mut source = words(&sample.input);
        let mut translated = words(&sample.target);
        source.sort_unstable();
        translated.sort_unstable();
        assert_eq!(source, translated);
        // Both sentences end with the full stop English shares with Russian.
        assert!(sample.input.iter().all(|&t| t < EN_BASE || t == PERIOD), "Russian side");
        assert!(sample.target.iter().all(|&t| t >= EN_BASE), "English side");
    }
}

#[test]
fn sentences_are_several_words_long() {
    let samples = samples(TransformerTask::Translate, 5000);
    // From "Кот спит ." / "the cat sleeps ." to "Тихо спит старый пёс ." /
    // "the old tiger often sees the blue house ."
    for sample in &samples {
        assert!((3..=7).contains(&sample.input.len()), "{sample:?}");
        assert!((4..=9).contains(&sample.target.len()), "{sample:?}");
    }
    let total: usize = samples.iter().map(|sample| sample.target.len()).sum();
    assert!(total > 4 * samples.len(), "mean English length below four words");
}

#[test]
fn english_word_order_is_fixed() {
    for sample in samples(TransformerTask::Translate, 5000) {
        let parsed = parse_english(&sample.target);
        // `часто` before the verb, an adverb of manner after it: never the other way round.
        assert_ne!(parsed.adverb, Some(OFTEN), "{:?}", sample.target);
    }
}

#[test]
fn sentences_make_sense() {
    let labels = vocab_labels();
    // What fits what: a thing is not `быстрый` or `тихий`, `любит` takes no
    // adverb and `видит` only `часто`.
    let thing_adjectives = ["красный", "синий", "старый", "маленький"];
    let adverbs_of = |verb: usize| match labels[verb].as_str() {
        "спит" => &["тихо", "часто"][..],
        "бежит" => &["быстро", "медленно", "часто"][..],
        "видит" => &["часто"][..],
        "любит" => &[][..],
        other => unreachable!("verb {other}"),
    };
    let mut objects_by_verb: BTreeMap<usize, BTreeSet<bool>> = BTreeMap::new();

    for sample in samples(TransformerTask::Translate, 5000) {
        let parsed = parse_english(&sample.target);
        let reads = |word: usize| labels[word].as_str();
        // Only a living being acts, and only a thing is acted upon.
        assert!(parsed.subject.1 < ANIMATE_NOUNS, "a thing acts: {:?}", sample.target);
        if let Some((adjectives, noun)) = &parsed.object {
            assert!(*noun >= ANIMATE_NOUNS, "a living being as object: {:?}", sample.target);
            assert!(
                adjectives.iter().all(|&a| thing_adjectives.contains(&reads(a))),
                "{:?}",
                sample.target
            );
        }
        // The adverb goes with the verb.
        if let Some(adverb) = parsed.adverb {
            assert!(
                adverbs_of(parsed.verb).contains(&reads(adverb)),
                "{} with {}: {:?}",
                reads(adverb),
                reads(parsed.verb),
                sample.target
            );
        }
        objects_by_verb.entry(parsed.verb).or_default().insert(parsed.object.is_some());
    }
    // A verb takes an object always or never, and both kinds of verb occur.
    for (verb, objects) in &objects_by_verb {
        assert_eq!(objects.len(), 1, "{} takes an object now and then", labels[*verb]);
    }
    assert_eq!(objects_by_verb.len(), VERBS.len(), "every verb occurs");
    let kinds: BTreeSet<bool> = objects_by_verb.values().map(|objects| *objects.iter().next().unwrap()).collect();
    assert_eq!(kinds, BTreeSet::from([false, true]), "both verb kinds occur");
}

#[test]
fn russian_reads_as_a_sentence() {
    for sample in samples(TransformerTask::Translate, 5000) {
        let sentence = &sample.input;
        assert_eq!(sentence.last(), Some(&PERIOD), "{sentence:?}");
        let body = &sentence[..sentence.len() - 1];
        let verb_at = body
            .iter()
            .position(|&t| VERBS.contains(&meaning(t)))
            .expect("a verb");
        assert!(
            body[verb_at + 1..].iter().all(|&t| !VERBS.contains(&meaning(t))),
            "two verbs: {sentence:?}"
        );

        if ADVERBS.contains(&meaning(body[0])) {
            // "Тихо спит красный кот.": an adverb of manner leads, the subject follows the verb.
            assert_ne!(meaning(body[0]), OFTEN, "часто leads: {sentence:?}");
            assert_eq!(verb_at, 1, "{sentence:?}");
            let (_, subject, rest) = take_phrase(&body[2..]);
            assert!(subject < ANIMATE_NOUNS, "a thing acts: {sentence:?}");
            assert!(rest.is_empty(), "tokens after the subject: {sentence:?}");
            continue;
        }

        let (adjectives, subject, _) = take_phrase(body);
        assert!(subject < ANIMATE_NOUNS, "a thing acts: {sentence:?}");
        // Between the subject and the verb stands at most one adverb.
        let before_verb = verb_at - adjectives.len() - 1;
        assert!(before_verb <= 1, "{sentence:?}");
        assert!(body[adjectives.len() + 1..verb_at].iter().all(|&t| ADVERBS.contains(&meaning(t))));

        // After the verb comes an object or an adverb of manner.
        let tail = &body[verb_at + 1..];
        let manner = |&t: &usize| ADVERBS.contains(&meaning(t)) && meaning(t) != OFTEN;
        if tail.first().is_some_and(manner) {
            assert_eq!(before_verb, 0, "two adverbs: {sentence:?}");
            assert_eq!(tail.len(), 1, "{sentence:?}");
        } else if !tail.is_empty() {
            let (_, object, rest) = take_phrase(tail);
            assert!(object >= ANIMATE_NOUNS, "a living being as object: {sentence:?}");
            assert!(rest.len() <= 1, "{sentence:?}");
            assert!(rest.iter().all(manner), "{sentence:?}");
        }
    }
}

#[test]
fn russian_word_order_is_shuffled_now_and_then() {
    let samples = samples(TransformerTask::Translate, 5000);
    let same_order = samples
        .iter()
        .filter(|sample| words(&sample.input) == words(&sample.target))
        .count();
    // Most sentences read in the same order; an adverb of manner before the
    // verb or at the head of the sentence makes the rest.
    assert!(same_order > samples.len() / 2, "only {same_order} of {} keep the order", samples.len());
    let shuffled = samples.len() - same_order;
    assert!(shuffled > samples.len() / 20, "only {shuffled} of {} shuffled", samples.len());
}

#[test]
fn reverse_is_the_input_backwards() {
    for sample in samples(TransformerTask::Reverse, 5000) {
        assert_eq!(*sample.input.last().unwrap(), PERIOD);
        assert_eq!(*sample.target.last().unwrap(), PERIOD);
        // The words come back from the last to the first; the full stop stays at the end.
        let mut reversed = sample.input[..sample.input.len() - 1].to_vec();
        reversed.reverse();
        assert_eq!(reversed, sample.target[..sample.target.len() - 1]);
    }
}

#[test]
fn labels_cover_the_vocabulary_once() {
    let labels = vocab_labels();
    assert_eq!(labels.len(), VOCAB + 2);
    assert_eq!(labels[ARTICLE], "the");
    assert_eq!(labels[PERIOD], ".");
    assert_eq!(labels[VOCAB], "<s>");
    assert_eq!(labels[VOCAB + 1], "</s>");
    let mut sorted = labels.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), labels.len(), "labels repeat");
    assert!(labels[..EN_BASE].iter().all(|label| !label.is_ascii()));
    assert!(labels[EN_BASE..VOCAB].iter().all(|label| label.is_ascii()));
}

#[test]
fn engine_runs_both_tasks_on_the_default_config() {
    for task in TASKS {
        let mut engine = PlaygroundEngine::new(TransformerConfig::default(), task);
        engine.train_steps(5);
        let snapshot = engine.snapshot();
        assert_eq!(snapshot.alphabet_size, VOCAB);
        assert_eq!(snapshot.labels.len(), VOCAB + 2);
        assert_eq!(
            snapshot.enc_in_tokens.len(),
            snapshot.attention.enc_self[0][0][0].len(),
            "encoder rows line up with the encoder input"
        );
    }
}
