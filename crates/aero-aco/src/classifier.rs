use aero_core::RequestKind;
use serde::{Deserialize, Serialize};

/// Supported prompt categories for strategy selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptCategory {
    SimpleFactual,
    MathematicalReasoning,
    Coding,
    Summarization,
    LongContext,
    ComplexMultiStep,
    StructuredExtraction,
    CreativeGeneration,
    Unknown,
}

impl PromptCategory {
    pub const ALL: [PromptCategory; 9] = [
        PromptCategory::SimpleFactual,
        PromptCategory::MathematicalReasoning,
        PromptCategory::Coding,
        PromptCategory::Summarization,
        PromptCategory::LongContext,
        PromptCategory::ComplexMultiStep,
        PromptCategory::StructuredExtraction,
        PromptCategory::CreativeGeneration,
        PromptCategory::Unknown,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            PromptCategory::SimpleFactual => "simple_factual",
            PromptCategory::MathematicalReasoning => "mathematical_reasoning",
            PromptCategory::Coding => "coding",
            PromptCategory::Summarization => "summarization",
            PromptCategory::LongContext => "long_context",
            PromptCategory::ComplexMultiStep => "complex_multi_step",
            PromptCategory::StructuredExtraction => "structured_extraction",
            PromptCategory::CreativeGeneration => "creative_generation",
            PromptCategory::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComplexityBucket {
    Low,
    Medium,
    High,
}

/// Configurable keyword rule for lightweight local category classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryRule {
    pub category: PromptCategory,
    pub keywords: Vec<String>,
    pub min_tokens: Option<usize>,
}

/// Lightweight local features extracted from an incoming prompt without LLM calls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptFeatures {
    pub category: PromptCategory,
    pub complexity: ComplexityBucket,
    pub estimated_tokens: usize,
    pub char_len: usize,
    pub line_count: usize,
    pub has_code_markers: bool,
    pub has_math_markers: bool,
    pub has_json_schema_markers: bool,
    pub ambiguity_score: f64,
    pub shared_prefix_tokens: usize,
}

pub fn default_category_rules() -> Vec<CategoryRule> {
    vec![
        CategoryRule {
            category: PromptCategory::Coding,
            keywords: vec![
                "fn ".into(),
                "def ".into(),
                "class ".into(),
                "impl ".into(),
                "function".into(),
                "compile".into(),
                "refactor".into(),
                "debug".into(),
                "rust".into(),
                "python".into(),
                "```".into(),
            ],
            min_tokens: None,
        },
        CategoryRule {
            category: PromptCategory::MathematicalReasoning,
            keywords: vec![
                "solve".into(),
                "equation".into(),
                "integral".into(),
                "derivative".into(),
                "theorem".into(),
                "proof".into(),
                "calculate".into(),
                "probability".into(),
            ],
            min_tokens: None,
        },
        CategoryRule {
            category: PromptCategory::StructuredExtraction,
            keywords: vec![
                "json".into(),
                "schema".into(),
                "extract".into(),
                "csv".into(),
                "yaml".into(),
                "fields".into(),
                "parse".into(),
            ],
            min_tokens: None,
        },
        CategoryRule {
            category: PromptCategory::Summarization,
            keywords: vec![
                "summarize".into(),
                "summary".into(),
                "tl;dr".into(),
                "key points".into(),
                "condense".into(),
            ],
            min_tokens: None,
        },
        CategoryRule {
            category: PromptCategory::CreativeGeneration,
            keywords: vec![
                "story".into(),
                "poem".into(),
                "brainstorm".into(),
                "creative".into(),
                "essay".into(),
                "write a".into(),
            ],
            min_tokens: None,
        },
        CategoryRule {
            category: PromptCategory::ComplexMultiStep,
            keywords: vec![
                "step by step".into(),
                "step-by-step".into(),
                "compare".into(),
                "analyze".into(),
                "design".into(),
                "architecture".into(),
                "plan".into(),
            ],
            min_tokens: None,
        },
    ]
}

/// Extracts lightweight prompt features in O(min(len, 2048)) time with zero LLM calls.
pub fn extract_prompt_features(
    prompt: Option<&str>,
    prompt_tokens: usize,
    shared_prefix_tokens: usize,
    kind: RequestKind,
    custom_rules: Option<&[CategoryRule]>,
) -> PromptFeatures {
    let text = prompt.unwrap_or("");
    let char_len = text.len();
    // Bound scan window to keep online overhead well under 1ms even on huge prompts.
    let scan_end = text
        .char_indices()
        .take_while(|(idx, _)| *idx < 2048)
        .last()
        .map(|(idx, ch)| idx + ch.len_utf8())
        .unwrap_or(0);
    let sample = &text[..scan_end];
    let lower = sample.to_ascii_lowercase();

    let line_count = if text.is_empty() {
        1
    } else {
        sample.bytes().filter(|&b| b == b'\n').count() + 1
    };

    let has_code_markers = lower.contains("```")
        || lower.contains("fn ")
        || lower.contains("def ")
        || lower.contains("import ")
        || lower.contains("struct ");
    let has_math_markers = lower.contains('=')
        || lower.contains("solve")
        || lower.contains("equation")
        || lower.contains("integral")
        || lower.contains("theorem");
    let has_json_schema_markers =
        lower.contains("json") || lower.contains("schema") || (lower.contains('{') && lower.contains('}'));

    let effective_tokens = prompt_tokens.max(char_len / 4).max(1);

    let rules = custom_rules.unwrap_or(&[]);
    let mut matched_category: Option<PromptCategory> = None;

    // Check custom rules first, then built-in rules.
    for rule in rules.iter() {
        if let Some(min_t) = rule.min_tokens {
            if effective_tokens < min_t {
                continue;
            }
        }
        if rule.keywords.iter().any(|kw| lower.contains(&kw.to_ascii_lowercase())) {
            matched_category = Some(rule.category);
            break;
        }
    }

    if matched_category.is_none() {
        if effective_tokens >= 1024 {
            matched_category = Some(PromptCategory::LongContext);
        } else {
            let defaults = default_category_rules();
            for rule in &defaults {
                if rule.keywords.iter().any(|kw| lower.contains(kw)) {
                    matched_category = Some(rule.category);
                    break;
                }
            }
        }
    }

    let category = matched_category.unwrap_or_else(|| match kind {
        RequestKind::BatchSummarization => PromptCategory::Summarization,
        RequestKind::RagQuery if effective_tokens >= 512 => PromptCategory::LongContext,
        RequestKind::RagQuery => PromptCategory::ComplexMultiStep,
        RequestKind::Embedding => PromptCategory::SimpleFactual,
        RequestKind::Completion | RequestKind::Chat => {
            if text.is_empty() && effective_tokens < 192 {
                PromptCategory::SimpleFactual
            } else if effective_tokens >= 768 {
                PromptCategory::LongContext
            } else if effective_tokens < 128 {
                PromptCategory::SimpleFactual
            } else {
                PromptCategory::Unknown
            }
        }
    });

    let complexity = if effective_tokens >= 768
        || matches!(
            category,
            PromptCategory::ComplexMultiStep | PromptCategory::LongContext
        ) {
        ComplexityBucket::High
    } else if effective_tokens >= 200
        || matches!(
            category,
            PromptCategory::Coding
                | PromptCategory::MathematicalReasoning
                | PromptCategory::StructuredExtraction
        )
    {
        ComplexityBucket::Medium
    } else {
        ComplexityBucket::Low
    };

    // Lightweight ambiguity heuristic: short prompts with multiple questions or vague pronouns.
    let question_marks = sample.bytes().filter(|&b| b == b'?').count();
    let ambiguity_score = if text.is_empty() {
        0.2
    } else {
        let len_factor = if effective_tokens < 24 { 0.35 } else { 0.05 };
        let q_factor = (question_marks as f64 * 0.15).min(0.45);
        (len_factor + q_factor).clamp(0.0, 1.0)
    };

    PromptFeatures {
        category,
        complexity,
        estimated_tokens: effective_tokens,
        char_len,
        line_count,
        has_code_markers,
        has_math_markers,
        has_json_schema_markers,
        ambiguity_score,
        shared_prefix_tokens,
    }
}
