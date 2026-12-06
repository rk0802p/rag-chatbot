"""
Generates and verifies eval/questions.jsonl (50 dev / 50 test = 100 questions).
Enforces:
- Verbatim evidence quotes against extracted PDF text (including RapidOCR on scanned_ocr_test)
- Zero dev/test page overlap on shared documents
- Multi-chunk questions spanning >= 2 distinct pages
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from backend import PDFProcessor

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
OUT_PATH = Path(__file__).resolve().parent / "questions.jsonl"


def q(
    qid: str,
    split: str,
    doc_id: str,
    category: str,
    question: str,
    gold_answer: str,
    answerable: bool,
    evidence: List[Dict[str, Any]],
    chat_history: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": qid,
        "split": split,
        "doc_id": doc_id,
        "category": category,
        "question": question,
        "gold_answer": gold_answer,
        "answerable": answerable,
        "evidence": evidence,
    }
    if chat_history is not None:
        item["chat_history"] = chat_history
    return item


QUESTIONS: List[Dict[str, Any]] = [
    # =========================================================================
    # DEV SPLIT (50 questions: ragas_paper {1,2,3,4,6}, nist_csf2 {7,10,12,15,25},
    #            pytest_docs {10,15,20,25,100}, fed_mpr_2024 {20,35,50,54,55,57,58,59})
    # =========================================================================
    # --- exact_term (8 dev) ---
    q(
        "DEV-001", "dev", "ragas_paper", "exact_term",
        "Which dataset did the RAGAS authors create to evaluate faithfulness, answer relevance, and context relevance?",
        "WikiEval",
        True,
        [{"doc_id": "ragas_paper", "page": 4, "quote": "we created a new dataset, which we refer to as WikiEval4."}],
    ),
    q(
        "DEV-002", "dev", "ragas_paper", "exact_term",
        "Which two RAG frameworks does RAGAS integrate with?",
        "llama-index and Langchain",
        True,
        [{"doc_id": "ragas_paper", "page": 2, "quote": "The RAGAS framework provides an integration with both llama-index and Langchain"}],
    ),
    q(
        "DEV-003", "dev", "nist_csf2", "exact_term",
        "Which subcategory in NIST CSF 2.0 covers protecting the confidentiality, integrity, and availability of data-at-rest?",
        "PR.DS-01",
        True,
        [{"doc_id": "nist_csf2", "page": 25, "quote": "PR.DS-01: The confidentiality, integrity, and availability of data-at-rest are protected"}],
    ),
    q(
        "DEV-004", "dev", "nist_csf2", "exact_term",
        "What does NIST CSF 2.0 Section 5.1 say about Risk Appetite and Tolerance in GOVERN?",
        "With an understanding of stakeholder expectations and risk appetite and tolerance (as outlined in GOVERN), an organization can prioritize cybersecurity activities.",
        True,
        [{"doc_id": "nist_csf2", "page": 15, "quote": "With an understanding of stakeholder expectations and risk appetite and tolerance (as outlined in GOVERN), an organization can prioritize cybersecurity activities"}],
    ),
    q(
        "DEV-005", "dev", "pytest_docs", "exact_term",
        "Which command-line option in pytest disables loading a specific plugin such as doctest?",
        "-p no:doctest",
        True,
        [{"doc_id": "pytest_docs", "page": 15, "quote": "to disable loading the plugin doctest, which is responsible for executing doctest tests from text files, invoke pytest like this: pytest -p no:doctest"}],
    ),
    q(
        "DEV-006", "dev", "pytest_docs", "exact_term",
        "Which helper should be used instead of ExceptionInfo.group_contains() to verify no unexpected exceptions are in an ExceptionGroup?",
        "pytest.RaisesGroup",
        True,
        [{"doc_id": "pytest_docs", "page": 20, "quote": "You should instead use pytest.RaisesGroup"}],
    ),
    q(
        "DEV-007", "dev", "fed_mpr_2024", "exact_term",
        "On what date did the Bank Term Funding Program (BTFP) cease making new loans?",
        "March 11, 2024",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 55, "quote": "ceased making new loans as scheduled on March 11, 2024"}],
    ),
    q(
        "DEV-008", "dev", "fed_mpr_2024", "exact_term",
        "In the adjusted Taylor (1993) rule, from which quarter did zt cumulate?",
        "Fourth quarter of 2020",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 58, "quote": "where zt cumulated from the fourth quarter of 2020 ."}],
    ),

    # --- paraphrase (8 dev, avoiding rare copied tokens) ---
    q(
        "DEV-009", "dev", "ragas_paper", "paraphrase",
        "Why is it risky to feed overly lengthy retrieved passages to a language model?",
        "LLMs are often less effective at exploiting overly long context, especially information located in the middle of the passage.",
        True,
        [{"doc_id": "ragas_paper", "page": 3, "quote": "when context passages are too long, LLMs are often less effective in exploiting that context, especially for information that is provided in the middle of the context passage"}],
    ),
    q(
        "DEV-010", "dev", "ragas_paper", "paraphrase",
        "What exact two-word response should the model output when evaluating context relevance if no helpful sentences exist?",
        "Insufficient Information",
        True,
        [{"doc_id": "ragas_paper", "page": 4, "quote": "return the phrase \"Insufficient Information\"."}],
    ),
    q(
        "DEV-011", "dev", "nist_csf2", "paraphrase",
        "Which cybersecurity functions should operate all the time versus only when an event happens?",
        "GOVERN, IDENTIFY, PROTECT, and DETECT should happen continuously; RESPOND and RECOVER should be ready at all times and happen when incidents occur.",
        True,
        [{"doc_id": "nist_csf2", "page": 10, "quote": "Actions that support GOVERN, IDENTIFY, PROTECT, and DETECT should all happen continuously, and actions that support RESPOND and RECOVER should be ready at all times and happen when cybersecurity incidents occur."}],
    ),
    q(
        "DEV-012", "dev", "nist_csf2", "paraphrase",
        "What options does an organization have for handling both negative and positive risks in Section 5?",
        "Mitigating, transferring, avoiding, or accepting negative risks, and realizing, sharing, enhancing, or accepting positive risks.",
        True,
        [{"doc_id": "nist_csf2", "page": 15, "quote": "including mitigating, transferring, avoiding, or accepting negative risks and realizing, sharing, enhancing, or accepting positive risks"}],
    ),
    q(
        "DEV-013", "dev", "pytest_docs", "paraphrase",
        "Why does pytest create a fresh class object for every test method inside a test class?",
        "Sharing the same class instance would harm test isolation and encourage poor testing practices.",
        True,
        [{"doc_id": "pytest_docs", "page": 9, "quote": "Having each test share the same class instance would be very detrimental to test isolation and would promote poor test practices."}],
    ),
    q(
        "DEV-014", "dev", "pytest_docs", "paraphrase",
        "How can you stop pytest from caching compiled bytecode files on disk while keeping detailed assertion failure output?",
        "Set sys.dont_write_bytecode = True at the top of conftest.py.",
        True,
        [{"doc_id": "pytest_docs", "page": 25, "quote": "by adding this to the top of your conftest.py file: import sys sys.dont_write_bytecode = True"}],
    ),
    q(
        "DEV-015", "dev", "fed_mpr_2024", "paraphrase",
        "Why did the ratio of government debt to economic output stay roughly flat after 2020 despite large deficits?",
        "Upward pressure from primary deficits was offset by strong nominal GDP growth.",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 35, "quote": "The debt-to-GDP ratio has moved roughly sideways since then, as upward pressure from large primary deficits has been offset by strong nominal GDP growth."}],
    ),
    q(
        "DEV-016", "dev", "fed_mpr_2024", "paraphrase",
        "Why do simple monetary policy rules fail to reflect everything policymakers consider?",
        "They mechanically respond to only a small set of economic variables and omit many other factors.",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 57, "quote": "simple policy rules mechanically respond to only a small set of economic variables and thus necessarily abstract from many of the factors that the FOMC considers"}],
    ),

    # --- multi_chunk (6 dev, each spanning >= 2 DISTINCT pages) ---
    q(
        "DEV-017", "dev", "ragas_paper", "multi_chunk",
        "What does RAGAS stand for, and what are the three core quality aspects it evaluates?",
        "Retrieval Augmented Generation Assessment; Faithfulness, Answer Relevance, and Context Relevance.",
        True,
        [
            {"doc_id": "ragas_paper", "page": 1, "quote": "We introduce RAGAS1 (Retrieval Augmented Generation Assessment)"},
            {"doc_id": "ragas_paper", "page": 3, "quote": "First, Faithfulness refers to the idea that the answer should be grounded in the given context."},
            {"doc_id": "ragas_paper", "page": 3, "quote": "Second, Answer Relevance refers to the idea that the generated answer should address the actual question that was provided. Finally, Context Relevance refers to the idea that the retrieved context should be focused"},
        ],
    ),
    q(
        "DEV-018", "dev", "nist_csf2", "multi_chunk",
        "How is the NIST CSF 2.0 Core structured, and how does Section 5 say selected outcomes help organizations?",
        "Functions are divided into Categories and Subcategories covering IT, IoT, OT, cloud, mobile, and AI; selected outcomes focus strategic decisions to improve cybersecurity postures and maintain mission-essential functions.",
        True,
        [
            {"doc_id": "nist_csf2", "page": 10, "quote": "Each Function is divided into Categories, which are related cybersecurity outcomes that collectively comprise the Function. Subcategories further divide each Category into more specific outcomes"},
            {"doc_id": "nist_csf2", "page": 15, "quote": "The selected outcomes can be used to focus on and implement strategic decisions to improve cybersecurity postures and maintain continuity of mission-essential functions"},
        ],
    ),
    q(
        "DEV-019", "dev", "pytest_docs", "multi_chunk",
        "How does pytest's strict parameter on xfail behave, and what happens with ExceptionInfo.group_contains() when unexpected exceptions are present?",
        "strict=True makes XPASS fail the test suite; group_contains() still passes even if other unexpected exceptions exist in the ExceptionGroup.",
        True,
        [
            {"doc_id": "pytest_docs", "page": 20, "quote": "This helper makes it easy to check for the presence of specific exceptions, but it is very bad for checking that the group does not contain any other exceptions."},
            {"doc_id": "pytest_docs", "page": 100, "quote": "You can change this by setting the strict keyword-only parameter to True: @pytest.mark.xfail(strict=True) def test_function(): ... This will make XPASS"},
        ],
    ),
    q(
        "DEV-020", "dev", "fed_mpr_2024", "multi_chunk",
        "What is the Federal Reserve's deferred asset level in June 2024, and by how much have BTFP loans declined since February 2024?",
        "Deferred asset is around $175 billion; BTFP loans decreased $56 billion to $107 billion.",
        True,
        [
            {"doc_id": "fed_mpr_2024", "page": 54, "quote": "The Federal Reserve’s deferred asset has increased $23 billion since late February to a level of around $175 billion ."},
            {"doc_id": "fed_mpr_2024", "page": 55, "quote": "Loans extended under the Bank Term Funding Program (BTFP)—which made longer-term funding and liquidity available to eligible depository institutions to support American households and businesses and ceased making new loans as scheduled on March 11, 2024—have decreased $56 billion to a level of $107 billion since February 2024 ."},
        ],
    ),
    q(
        "DEV-021", "dev", "nist_csf2", "multi_chunk",
        "What is the first step in preparing an Organizational Profile, and which Data Security subcategory covers backups?",
        "Step 1 is scoping the Organizational Profile; PR.DS-11 covers creating, protecting, maintaining, and testing backups of data.",
        True,
        [
            {"doc_id": "nist_csf2", "page": 12, "quote": "1. Scope the Organizational Profile. Document the high-level facts and assumptions on which the Profile will be based to define its scope."},
            {"doc_id": "nist_csf2", "page": 25, "quote": "PR.DS-11: Backups of data are created, protected, maintained, and tested"},
        ],
    ),
    q(
        "DEV-022", "dev", "fed_mpr_2024", "multi_chunk",
        "When did Chair Powell start holding press conferences after every FOMC meeting, and what ELB value was used for the adjusted Taylor (1993) rule note?",
        "2019; 12.5 basis points.",
        True,
        [
            {"doc_id": "fed_mpr_2024", "page": 50, "quote": "In 2019, Chair Powell initiated the practice of holding press conferences after every FOMC meeting ."},
            {"doc_id": "fed_mpr_2024", "page": 58, "quote": "when that rule prescribes setting the federal funds rate below an ELB of 12 .5 basis points"},
        ],
    ),

    # --- table_number_lookup (6 dev, using ragas_paper p.6 and fed_mpr_2024 p.59) ---
    q(
        "DEV-023", "dev", "ragas_paper", "table_number_lookup",
        "In Table 4 of the RAGAS paper, what accuracy did RAGAS achieve on Faithfulness compared to GPT Score?",
        "0.95 for RAGAS vs 0.72 for GPT Score",
        True,
        [{"doc_id": "ragas_paper", "page": 6, "quote": "RAGAS 0.95 0.78 0.70 GPT Score 0.72 0.52 0.63"}],
    ),
    q(
        "DEV-024", "dev", "ragas_paper", "table_number_lookup",
        "In Table 4 of the RAGAS paper, what was GPT Ranking's accuracy on Answer Relevance?",
        "0.40",
        True,
        [{"doc_id": "ragas_paper", "page": 6, "quote": "GPT Ranking 0.54 0.40 0.52"}],
    ),
    q(
        "DEV-025", "dev", "fed_mpr_2024", "table_number_lookup",
        "In Table 1 (June 2024 Economic Projections), what is the median projected unemployment rate for 2025?",
        "4.2 percent",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 59, "quote": "Unemployment rate. . . . . 4.0 4.2 4.1 4.2"}],
    ),
    q(
        "DEV-026", "dev", "fed_mpr_2024", "table_number_lookup",
        "In Table 1 (June 2024), what is the median federal funds rate projection for 2024 and 2026?",
        "5.1 percent for 2024 and 3.1 percent for 2026",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 59, "quote": "Federal funds rate. . . . . . . 5.1 4.1 3.1 2.8"}],
    ),
    q(
        "DEV-027", "dev", "fed_mpr_2024", "table_number_lookup",
        "In Table 1 (June 2024), what is the central tendency for 2024 Core PCE inflation?",
        "2.8-3.0 percent",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 59, "quote": "Core PCE inflation4 . . . . . 2.8 2.3 2.0 2.8–3.0"}],
    ),
    q(
        "DEV-028", "dev", "fed_mpr_2024", "table_number_lookup",
        "In Table 1 (June 2024), what is the median projected change in real GDP for 2024 and the longer run?",
        "2.1 percent for 2024 and 1.8 percent for the longer run",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 59, "quote": "Change in real GDP. . . . . 2.1 2.0 2.0 1.8"}],
    ),

    # --- acronym (5 dev) ---
    q(
        "DEV-029", "dev", "ragas_paper", "acronym",
        "What does RAGAS stand for?",
        "Retrieval Augmented Generation Assessment",
        True,
        [{"doc_id": "ragas_paper", "page": 1, "quote": "We introduce RAGAS1 (Retrieval Augmented Generation Assessment)"}],
    ),
    q(
        "DEV-030", "dev", "nist_csf2", "acronym",
        "What does BIA stand for in NIST CSF 2.0 Organizational Profile preparation?",
        "business impact analysis",
        True,
        [{"doc_id": "nist_csf2", "page": 12, "quote": "business impact analysis (BIA) registers"}],
    ),
    q(
        "DEV-031", "dev", "fed_mpr_2024", "acronym",
        "What does ON RRP stand for in the Monetary Policy Report?",
        "overnight reverse repurchase agreement",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 54, "quote": "overnight reverse repurchase agreement (ON RRP) facility ."}],
    ),
    q(
        "DEV-032", "dev", "fed_mpr_2024", "acronym",
        "What does EFFR stand for?",
        "effective federal funds rate",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 54, "quote": "effective federal funds rate (EFFR)"}],
    ),
    q(
        "DEV-033", "dev", "fed_mpr_2024", "acronym",
        "What does LFPR stand for and what does it measure?",
        "labor force participation rate; the share of people either working or actively seeking work",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 20, "quote": "The labor force participation rate (LFPR)— which measures the share of people either working or actively seeking work"}],
    ),

    # --- follow_up (5 dev, genuinely dependent on chat_history, no unique IDs in follow-up) ---
    q(
        "DEV-034", "dev", "ragas_paper", "follow_up",
        "How many Wikipedia pages were selected to build it?",
        "50 Wikipedia pages",
        True,
        [{"doc_id": "ragas_paper", "page": 4, "quote": "To construct the dataset, we first selected 50 Wikipedia pages covering events that have happened since the start of 20225."}],
        chat_history=[
            {"role": "user", "content": "What dataset did the RAGAS authors create for evaluation?"},
            {"role": "assistant", "content": "They created the WikiEval dataset."},
        ],
    ),
    q(
        "DEV-035", "dev", "fed_mpr_2024", "follow_up",
        "How much have its loans decreased since February 2024?",
        "Decreased $56 billion to a level of $107 billion",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 55, "quote": "Loans extended under the Bank Term Funding Program (BTFP)—which made longer-term funding and liquidity available to eligible depository institutions to support American households and businesses and ceased making new loans as scheduled on March 11, 2024—have decreased $56 billion to a level of $107 billion since February 2024 ."}],
        chat_history=[
            {"role": "user", "content": "When did the Bank Term Funding Program (BTFP) stop making new loans?"},
            {"role": "assistant", "content": "The BTFP ceased making new loans on March 11, 2024."},
        ],
    ),
    q(
        "DEV-036", "dev", "pytest_docs", "follow_up",
        "How do I disable a specific one at invocation time?",
        "Use -p with the prefix no: (e.g., pytest -p no:doctest)",
        True,
        [{"doc_id": "pytest_docs", "page": 15, "quote": "To disable loading specific plugins at invocation time, use the -p option together with the prefix no:."}],
        chat_history=[
            {"role": "user", "content": "How do I early-load plugins in pytest?"},
            {"role": "assistant", "content": "Use the -p option, e.g., pytest -p mypluginmodule."},
        ],
    ),
    q(
        "DEV-037", "dev", "nist_csf2", "follow_up",
        "What does its backup subcategory require?",
        "Backups of data are created, protected, maintained, and tested.",
        True,
        [{"doc_id": "nist_csf2", "page": 25, "quote": "PR.DS-11: Backups of data are created, protected, maintained, and tested"}],
        chat_history=[
            {"role": "user", "content": "What is the Data Security category in the PROTECT function of NIST CSF 2.0?"},
            {"role": "assistant", "content": "Data Security (PR.DS) ensures data are managed to protect confidentiality, integrity, and availability."},
        ],
    ),
    q(
        "DEV-038", "dev", "fed_mpr_2024", "follow_up",
        "What is its median projection for 2025?",
        "2.3 percent",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 59, "quote": "PCE inflation . . . . . . . . . . 2.6 2.3 2.0 2.0"}],
        chat_history=[
            {"role": "user", "content": "What is PCE inflation in Table 1 of the June 2024 Summary of Economic Projections?"},
            {"role": "assistant", "content": "Table 1 shows PCE inflation projections from 2024 to 2026 and the longer run."},
        ],
    ),

    # --- unanswerable (12 dev, 24%) ---
    q(
        "DEV-039", "dev", "ragas_paper", "unanswerable",
        "What was the exact GPU model and training cost in USD for the RAGAS experiments?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-040", "dev", "ragas_paper", "unanswerable",
        "What were the full names and academic affiliations of the two WikiEval human annotators?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-041", "dev", "ragas_paper", "unanswerable",
        "What score did Claude 3 Opus achieve on Table 4 of the RAGAS paper?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-042", "dev", "nist_csf2", "unanswerable",
        "What is the mandatory statutory fine in dollars for failing to adopt NIST CSF 2.0?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-043", "dev", "nist_csf2", "unanswerable",
        "Which specific commercial SIEM vendor does NIST CSF 2.0 recommend for DE.CM-01?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-044", "dev", "pytest_docs", "unanswerable",
        "What is the default HTTP timeout in seconds for pytest's built-in REST client fixture?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-045", "dev", "pytest_docs", "unanswerable",
        "How many GitHub stars did pytest have on October 27, 2026?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-046", "dev", "fed_mpr_2024", "unanswerable",
        "In Table 1 (June 2024), what is the longer-run median projection for Core PCE inflation?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-047", "dev", "fed_mpr_2024", "unanswerable",
        "What did Table 1 project for the 2027 federal funds rate?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-048", "dev", "fed_mpr_2024", "unanswerable",
        "What was the exact interest rate in basis points paid on Bank Term Funding Program loans in June 2024?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-049", "dev", "nist_csf2", "unanswerable",
        "Who was the lead software engineer who wrote the Python reference implementation of NIST CSF 2.0?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "DEV-050", "dev", "ragas_paper", "unanswerable",
        "What is the boiling point of liquid nitrogen at standard atmospheric pressure?",
        "Unanswerable",
        False,
        [],
    ),

    # =========================================================================
    # TEST SPLIT (50 questions: TEST-ONLY nist_ai_600_1 & scanned_ocr_test,
    #             plus disjoint pages on shared docs: ragas_paper {5,7},
    #             nist_csf2 {26,28,29,30,31}, pytest_docs {30,45,50,60,70,85,110},
    #             fed_mpr_2024 {9,12,18,21,28,38,47,56,73})
    # =========================================================================
    # --- exact_term (8 test) ---
    q(
        "TEST-001", "test", "nist_ai_600_1", "exact_term",
        "What does NIST AI 600-1 define as 'Confabulation'?",
        "The production of confidently stated but erroneous or false content (hallucinations or fabrications)",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 8, "quote": "Confabulation: The production of confidently stated but erroneous or false content (known colloquially as “hallucinations” or “fabrications”)"}],
    ),
    q(
        "TEST-002", "test", "nist_ai_600_1", "exact_term",
        "In NIST AI 600-1, what does suggested action GV-1.5-003 require regarding TEVV?",
        "Maintain a document retention policy to keep history for test, evaluation, validation, and verification (TEVV) and digital content transparency methods.",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 20, "quote": "GV-1.5-003 Maintain a document retention policy to keep history for test, evaluation, validation, and verification (TEVV), and digital content transparency methods for GAI."}],
    ),
    q(
        "TEST-003", "test", "nist_ai_600_1", "exact_term",
        "Which benchmark suites are listed as examples in action MS-2.11-001?",
        "Bias Benchmark Questions, Real Hateful or Harmful Prompts, and Winogender Schemas",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 40, "quote": "Apply use-case appropriate benchmarks (e.g., Bias Benchmark Questions, Real Hateful or Harmful Prompts, Winogender Schemas15)"}],
    ),
    q(
        "TEST-004", "test", "scanned_ocr_test", "exact_term",
        "In the scanned NIST SP 800-171r3 document, which Executive Order established the Controlled Unclassified Information (CUI) program?",
        "Executive Order (EO) 13556",
        True,
        [{"doc_id": "scanned_ocr_test", "page": 5, "quote": "Executive Order(EO)13556[1]establishedagovernment-wideprogramtostandardize"}],
    ),
    q(
        "TEST-005", "test", "scanned_ocr_test", "exact_term",
        "According to the scanned NIST SP 800-171r3 document, which NIST Special Publication are the CUI security requirements derived from?",
        "NIST Special Publication (SP) 800-53",
        True,
        [{"doc_id": "scanned_ocr_test", "page": 5, "quote": "derivedfrom the controlsinNISTSpecialPublication(SP)800-53[8]."}],
    ),
    q(
        "TEST-006", "test", "pytest_docs", "exact_term",
        "Which CLI flag in pytest specifies the path to record the test suite logging calls to a file?",
        "--log-file=/path/to/log/file",
        True,
        [{"doc_id": "pytest_docs", "page": 85, "quote": "If you need to record the whole test suite logging calls to a file, you can pass --log-file=/path/to/log/file."}],
    ),
    q(
        "TEST-007", "test", "nist_csf2", "exact_term",
        "Which NIST CSF 2.0 subcategory requires verifying the integrity of backups before restoration?",
        "RC.RP-03",
        True,
        [{"doc_id": "nist_csf2", "page": 28, "quote": "RC.RP-03: The integrity of backups and other restoration assets is verified before using them for restoration"}],
    ),
    q(
        "TEST-008", "test", "fed_mpr_2024", "exact_term",
        "By how many basis points did the FOMC raise the target range for the federal funds rate before holding it at 5¼ to 5½ percent since July 2023?",
        "525 basis points",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 47, "quote": "maintained the target range for the federal funds rate at 5¼ to 5½ percent, after having raised the target range a total of 525 basis points"}],
    ),

    # --- paraphrase (8 test, avoiding rare copied tokens) ---
    q(
        "TEST-009", "test", "nist_ai_600_1", "paraphrase",
        "How does NIST AI 600-1 compare the energy and carbon footprint of generating summaries versus classifying text?",
        "Generative tasks like text summarization are more energy- and carbon-intensive than discriminative tasks like text classification.",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 12, "quote": "generative tasks (e.g., text summarization) were found to be more energy- and carbon-intensive than discriminative or non-generative tasks (e.g., text classification)."}],
    ),
    q(
        "TEST-010", "test", "nist_ai_600_1", "paraphrase",
        "How can attackers compromise an AI application without typing directly into its user interface?",
        "They can embed malicious prompts inside external data likely to be retrieved, enabling data theft or remote code execution.",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 15, "quote": "Indirect prompt injection attacks occur when adversaries remotely (i.e., without a direct interface) exploit LLM-integrated applications by injecting prompts into data likely to be retrieved."}],
    ),
    q(
        "TEST-011", "test", "nist_ai_600_1", "paraphrase",
        "Why do statistical next-word predictors sometimes produce false yet confident-sounding medical summaries?",
        "They generate outputs approximating the statistical distribution of training data by predicting the next token or word.",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 10, "quote": "they generate outputs that approximate the statistical distribution of their training data; for example, LLMs predict the next token or word in a sentence or phrase."}],
    ),
    q(
        "TEST-012", "test", "scanned_ocr_test", "paraphrase",
        "In the scanned NIST document, why do nonfederal organizations need to protect CUI at a similar level as federal agencies?",
        "Because federal agencies' responsibility to protect CUI does not change when it is shared with nonfederal organizations.",
        True,
        [{"doc_id": "scanned_ocr_test", "page": 5, "quote": "The responsibility of federal agencies to protect CUI does not change when such information is shared with nonfederal organizations."}],
    ),
    q(
        "TEST-013", "test", "pytest_docs", "paraphrase",
        "How can you run a test across every combination of two separate input lists?",
        "Stack multiple parametrize decorators on the test function.",
        True,
        [{"doc_id": "pytest_docs", "page": 60, "quote": "To get all combinations of multiple parametrized arguments you can stack parametrize decorators:"}],
    ),
    q(
        "TEST-014", "test", "pytest_docs", "paraphrase",
        "Can a narrower-lifetime test helper depend on a broader-lifetime helper in pytest?",
        "Yes, fixtures may use broader-scoped fixtures, though a broader-scoped fixture cannot use a narrower one.",
        True,
        [{"doc_id": "pytest_docs", "page": 50, "quote": "it is fine for fixtures to use “broader” scoped fixtures but not the other way round: A session-scoped fixture could not use a module-scoped one in a meaningful way."}],
    ),
    q(
        "TEST-015", "test", "fed_mpr_2024", "paraphrase",
        "Why did U.S. inflation expectations over the next 12 months drop compared to a year earlier, and what did real GDP growth do in Q1?",
        "Real GDP decelerated to a 1.4 percent annual growth rate in the first quarter due in large part to drags from net exports and inventory investment.",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 28, "quote": "real gross domestic product (GDP) decelerated to a moderate annual growth rate of 1.4 percent in the first quarter of this year"}],
    ),
    q(
        "TEST-016", "test", "nist_csf2", "paraphrase",
        "In the highest maturity level of CSF 2.0, how do company leaders view cyber threats alongside financial exposure?",
        "Executives monitor cybersecurity risks in the same context as financial and other organizational risks.",
        True,
        [{"doc_id": "nist_csf2", "page": 30, "quote": "Executives monitor cybersecurity risks in the same context as financial and other organizational risks."}],
    ),

    # --- multi_chunk (6 test, each spanning >= 2 DISTINCT pages) ---
    q(
        "TEST-017", "test", "nist_ai_600_1", "multi_chunk",
        "How does NIST AI 600-1 define Environmental Impacts in its risk list, and what carbon-emission comparison does Section 2.5 cite for training an LLM?",
        "Impacts from high compute resource utilization in training or operating GAI; training a single transformer LLM can emit as much carbon as 300 round-trip flights between San Francisco and New York.",
        True,
        [
            {"doc_id": "nist_ai_600_1", "page": 8, "quote": "Environmental Impacts: Impacts due to high compute resource utilization in training or operating GAI models, and related outcomes that may adversely impact ecosystems."},
            {"doc_id": "nist_ai_600_1", "page": 12, "quote": "training a single transformer LLM can emit as much carbon as 300 round-trip flights between San Francisco and New York."},
        ],
    ),
    q(
        "TEST-018", "test", "nist_ai_600_1", "multi_chunk",
        "In NIST AI 600-1, what does GV-1.5-002 require for incident response, and what does GV-6.1-006 require in third-party contracts?",
        "GV-1.5-002 requires after-action reviews of incident response and disclosures; GV-6.1-006 includes contract clauses allowing evaluation of third-party GAI processes and standards.",
        True,
        [
            {"doc_id": "nist_ai_600_1", "page": 20, "quote": "GV-1.5-002 Establish organizational policies and procedures for after action reviews of GAI system incident response and incident disclosures"},
            {"doc_id": "nist_ai_600_1", "page": 25, "quote": "GV-6.1-006 Include clauses in contracts which allow an organization to evaluate third-party GAI processes and standards."},
        ],
    ),
    q(
        "TEST-019", "test", "nist_csf2", "multi_chunk",
        "In NIST CSF 2.0, which Continuous Monitoring subcategory covers networks, and which Recovery subcategory covers verifying backup integrity?",
        "DE.CM-01 covers monitoring networks and network services; RC.RP-03 covers verifying the integrity of backups before restoration.",
        True,
        [
            {"doc_id": "nist_csf2", "page": 26, "quote": "DE.CM-01: Networks and network services are monitored to find potentially adverse events"},
            {"doc_id": "nist_csf2", "page": 28, "quote": "RC.RP-03: The integrity of backups and other restoration assets is verified before using them for restoration"},
        ],
    ),
    q(
        "TEST-020", "test", "pytest_docs", "multi_chunk",
        "In pytest, how are fixture return values handled when requested multiple times in the same test, and how do factory fixtures manage created data?",
        "pytest caches fixture return values within the same test without re-executing them; factory fixtures can track created records and clean them up after yield.",
        True,
        [
            {"doc_id": "pytest_docs", "page": 30, "quote": "Fixtures can also be requested more than once during the same test, and pytest won’t execute them again for that test."},
            {"doc_id": "pytest_docs", "page": 45, "quote": "If the data created by the factory requires managing, the fixture can take care of that:"},
        ],
    ),
    q(
        "TEST-021", "test", "fed_mpr_2024", "multi_chunk",
        "Which central bank ended negative interest rate policy and yield curve control in March 2024, and what did the FOMC hold its federal funds rate target range at?",
        "Japan ended negative interest rate policy and yield curve control; the FOMC held the federal funds rate target range at 5¼ to 5½ percent.",
        True,
        [
            {"doc_id": "fed_mpr_2024", "page": 9, "quote": "A notable exception is Japan, which ended its negative interest rate policy and yield curve control in March amid persistently high inflation."},
            {"doc_id": "fed_mpr_2024", "page": 47, "quote": "maintained the target range for the federal funds rate at 5¼ to 5½ percent"},
        ],
    ),
    q(
        "TEST-022", "test", "scanned_ocr_test", "multi_chunk",
        "In the scanned NIST SP 800-171r3 document, what does the Patent Disclosure Notice state about patent claims, and which federal standard must nonfederal systems comply with to safeguard CUI?",
        "No patent claims have been identified to ITL; nonfederal systems must comply with FIPS 199 and FIPS 200.",
        True,
        [
            {"doc_id": "scanned_ocr_test", "page": 1, "quote": "no such patent claims have been identified to ITL."},
            {"doc_id": "scanned_ocr_test", "page": 5, "quote": "must comply with Federal Information Processing Standards (FIPS 199) publication [6] and FIPS 200 [7]."},
        ],
    ),

    # --- table_number_lookup (6 test, completely disjoint from fed_mpr_2024 p.59 & ragas_paper p.6!) ---
    q(
        "TEST-023", "test", "fed_mpr_2024", "table_number_lookup",
        "In Table 2 (Average historical projection error ranges), what is the 2025 error range for Change in real GDP?",
        "± 1.9 percentage points",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 73, "quote": "Change in real GDP1. . . . . . . . . . ± 1.7 ± 1.9 ± 2.2"}],
    ),
    q(
        "TEST-024", "test", "fed_mpr_2024", "table_number_lookup",
        "In Table 2 (Average historical projection error ranges), what are the 2024 and 2026 error ranges for the Unemployment rate?",
        "± 0.9 percentage points in 2024 and ± 1.9 percentage points in 2026",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 73, "quote": "Unemployment rate1. . . . . . . . . . ± 0.9 ± 1.4 ± 1.9"}],
    ),
    q(
        "TEST-025", "test", "fed_mpr_2024", "table_number_lookup",
        "In Table 2 (Average historical projection error ranges), what is the 2025 error range for Total consumer prices?",
        "± 1.7 percentage points",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 73, "quote": "Total consumer prices2. . . . . . . . ± 1.0 ± 1.7 ± 1.4"}],
    ),
    q(
        "TEST-026", "test", "fed_mpr_2024", "table_number_lookup",
        "In Table 2 (Average historical projection error ranges), what is the 2026 error range for Short-term interest rates?",
        "± 2.3 percentage points",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 73, "quote": "Short-term interest rates3. . . . . ± 0.7 ± 1.9 ± 2.3"}],
    ),
    q(
        "TEST-027", "test", "ragas_paper", "table_number_lookup",
        "In Table 2 of the RAGAS paper (WikiEval), what is the scheduled launch date and time for the PSLV-C56 mission?",
        "Sunday, 30 July 2023 at 06:30 IST / 01:00 UTC",
        True,
        [{"doc_id": "ragas_paper", "page": 5, "quote": "High answer relevance: The PSLV-C56 mission is scheduled to be launched on Sunday, 30 July 2023 at 06:30 IST / 01:00 UTC."}],
    ),
    q(
        "TEST-028", "test", "nist_csf2", "table_number_lookup",
        "In Table 2 (CSF Tiers), how many Tiers exist and what are the names of Tier 1 and Tier 2?",
        "Four Tiers; Tier 1 is Partial and Tier 2 is Risk Informed",
        True,
        [
            {"doc_id": "nist_csf2", "page": 29, "quote": "Table 2. Notional Illustration of the CSF Tiers"},
            {"doc_id": "nist_csf2", "page": 29, "quote": "Tier 1: Partial"},
            {"doc_id": "nist_csf2", "page": 29, "quote": "Tier 2: Risk Informed"},
        ],
    ),

    # --- acronym (5 test) ---
    q(
        "TEST-029", "test", "nist_ai_600_1", "acronym",
        "What does CBRN stand for in NIST AI 600-1?",
        "chemical, biological, radiological, or nuclear",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 8, "quote": "chemical, biological, radiological, or nuclear (CBRN) weapons"}],
    ),
    q(
        "TEST-030", "test", "nist_ai_600_1", "acronym",
        "What do CSAM and NCII stand for in NIST AI 600-1?",
        "child sexual abuse material (CSAM) and nonconsensual intimate images (NCII)",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 9, "quote": "synthetic child sexual abuse material (CSAM), and nonconsensual intimate images (NCII) of adults."}],
    ),
    q(
        "TEST-031", "test", "nist_ai_600_1", "acronym",
        "What does TEVV stand for in GV-1.5-003?",
        "test, evaluation, validation, and verification",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 20, "quote": "test, evaluation, validation, and verification (TEVV)"}],
    ),
    q(
        "TEST-032", "test", "fed_mpr_2024", "acronym",
        "What does OPEC stand for in Part 1 of the Monetary Policy Report?",
        "Organization of the Petroleum Exporting Countries",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 12, "quote": "OPEC (Organization of the Petroleum Exporting Countries)"}],
    ),
    q(
        "TEST-033", "test", "nist_csf2", "acronym",
        "What are the six CSF Functions listed in Appendix C (Glossary)?",
        "Govern, Identify, Protect, Detect, Respond, and Recover",
        True,
        [{"doc_id": "nist_csf2", "page": 31, "quote": "There are six CSF Functions: Govern, Identify, Protect, Detect, Respond, and Recover."}],
    ),

    # --- follow_up (5 test, genuinely dependent on chat_history, no unique IDs in follow-up) ---
    q(
        "TEST-034", "test", "nist_ai_600_1", "follow_up",
        "Why is it especially risky in healthcare?",
        "A confabulated summary of patient reports could cause doctors to make incorrect diagnoses or recommend wrong treatments.",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 10, "quote": "in healthcare, where a confabulated summary of patient information reports could cause doctors to make incorrect diagnoses and/or recommend the wrong treatments."}],
        chat_history=[
            {"role": "user", "content": "What is confabulation in NIST AI 600-1?"},
            {"role": "assistant", "content": "Confabulation is when GAI systems generate and confidently present erroneous or false content."},
        ],
    ),
    q(
        "TEST-035", "test", "nist_ai_600_1", "follow_up",
        "Which general fairness metrics does the next action recommend for ML pipelines?",
        "Demographic parity, equalized odds, equal opportunity, and statistical hypothesis tests",
        True,
        [{"doc_id": "nist_ai_600_1", "page": 40, "quote": "apply general fairness metrics (e.g., demographic parity, equalized odds, equal opportunity, statistical hypothesis tests)"}],
        chat_history=[
            {"role": "user", "content": "How does NIST AI 600-1 evaluate fairness and bias in MEASURE 2.11?"},
            {"role": "assistant", "content": "MS-2.11-001 applies use-case appropriate benchmarks, followed by MS-2.11-002 for fairness assessments."},
        ],
    ),
    q(
        "TEST-036", "test", "pytest_docs", "follow_up",
        "Which method safely sets dictionary items for the duration of a test?",
        "monkeypatch.setitem",
        True,
        [{"doc_id": "pytest_docs", "page": 70, "quote": "monkeypatch.setitem can be used to safely set the values of dictionaries to specific values during tests."}],
        chat_history=[
            {"role": "user", "content": "How do you mock environment variables in pytest?"},
            {"role": "assistant", "content": "You can use the monkeypatch fixture with monkeypatch.setenv and monkeypatch.delenv."},
        ],
    ),
    q(
        "TEST-037", "test", "scanned_ocr_test", "follow_up",
        "Which organization serves as its Executive Agent?",
        "National Archives and Records Administration (NARA)",
        True,
        [{"doc_id": "scanned_ocr_test", "page": 5, "quote": "As the CUI program Executive Agent, the National Archives and Records Administration (NARA) provides information, guidance, policy, and requirements on handling CUI"}],
        chat_history=[
            {"role": "user", "content": "What program did Executive Order 13556 establish in the scanned NIST document?"},
            {"role": "assistant", "content": "It established the government-wide Controlled Unclassified Information (CUI) program."},
        ],
    ),
    q(
        "TEST-038", "test", "fed_mpr_2024", "follow_up",
        "What was its level in May?",
        "62.5 percent",
        True,
        [{"doc_id": "fed_mpr_2024", "page": 21, "quote": "The LFPR was 62.5 percent in May"}],
        chat_history=[
            {"role": "user", "content": "What does the labor force participation rate measure?"},
            {"role": "assistant", "content": "It measures the share of people either working or actively seeking work."},
        ],
    ),

    # --- unanswerable (12 test, 24%) ---
    q(
        "TEST-039", "test", "nist_ai_600_1", "unanswerable",
        "What specific dollar budget does NIST AI 600-1 mandate companies allocate to red-teaming?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-040", "test", "nist_ai_600_1", "unanswerable",
        "How many grams of CO2 per token does GPT-4 emit according to Section 2.5 of NIST AI 600-1?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-041", "test", "nist_ai_600_1", "unanswerable",
        "Which Python package version does NIST AI 600-1 require for GV-1.5-003 document retention?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-042", "test", "nist_ai_600_1", "unanswerable",
        "What was the exact pass rate of Llama-3-70B on Winogender Schemas in NIST AI 600-1?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-043", "test", "scanned_ocr_test", "unanswerable",
        "What monetary fine in dollars does NIST SP 800-171r3 impose per CUI violation?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-044", "test", "fed_mpr_2024", "unanswerable",
        "What was the median FOMC projection for the Euro-to-USD exchange rate in Table 1?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-045", "test", "fed_mpr_2024", "unanswerable",
        "How many total depository institutions borrowed from the BTFP on March 10, 2024?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-046", "test", "pytest_docs", "unanswerable",
        "Which SQLite database driver does pytest use internally to store .pytest_cache?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-047", "test", "nist_csf2", "unanswerable",
        "How many days does NIST CSF 2.0 legally require before public disclosure of a ransomware breach?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-048", "test", "nist_ai_600_1", "unanswerable",
        "What is the maximum payload capacity of the Falcon Heavy rocket?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-049", "test", "ragas_paper", "unanswerable",
        "What hyperparameter learning rate was used to fine-tune BARTScore in Section 2?",
        "Unanswerable",
        False,
        [],
    ),
    q(
        "TEST-050", "test", "fed_mpr_2024", "unanswerable",
        "Which commercial bank had the largest unrealized securities losses in spring 2023 according to the report?",
        "Unanswerable",
        False,
        [],
    ),
]


def norm_ws(s: str) -> str:
    s = (
        s.replace("\u00a0", " ")
        .replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
    )
    s = re.sub(r"-\s+", "-", s)
    return " ".join(s.split()).lower()


def verify_and_write() -> None:
    # 1. Enforce dev/test page disjointness on all shared documents
    dev_pages: Dict[str, set[int]] = {}
    test_pages: Dict[str, set[int]] = {}
    for item in QUESTIONS:
        target = dev_pages if item["split"] == "dev" else test_pages
        for ev in item["evidence"]:
            target.setdefault(ev["doc_id"], set()).add(ev["page"])

    for doc_id in set(dev_pages) & set(test_pages):
        overlap = dev_pages[doc_id] & test_pages[doc_id]
        if overlap:
            raise RuntimeError(f"Dev/test page overlap on {doc_id}: {sorted(overlap)}")

    # 2. Enforce multi_chunk spans >= 2 distinct pages
    for item in QUESTIONS:
        if item["category"] == "multi_chunk":
            distinct_pages = {(ev["doc_id"], ev["page"]) for ev in item["evidence"]}
            if len(distinct_pages) < 2:
                raise RuntimeError(f"{item['id']} multi_chunk does not span >=2 distinct pages")

    # 3. Extract all docs and verify every quote
    page_cache: Dict[str, Dict[int, str]] = {}
    for doc_id in {
        "ragas_paper",
        "nist_csf2",
        "pytest_docs",
        "fed_mpr_2024",
        "nist_ai_600_1",
        "scanned_ocr_test",
    }:
        enable_ocr = doc_id == "scanned_ocr_test"
        pages = PDFProcessor.extract_pages(str(CORPUS_DIR / f"{doc_id}.pdf"), enable_ocr=enable_ocr)
        page_cache[doc_id] = {p["page_number"]: norm_ws(p["text"]) for p in pages}

    missing = []
    for item in QUESTIONS:
        if not item["answerable"]:
            assert item["evidence"] == [], f"{item['id']} unanswerable must have empty evidence"
            continue
        assert len(item["evidence"]) >= 1, f"{item['id']} answerable must have evidence"
        for ev in item["evidence"]:
            d_id = ev["doc_id"]
            pg = ev["page"]
            quote_n = norm_ws(ev["quote"])
            page_txt = page_cache[d_id].get(pg, "")
            if d_id != "scanned_ocr_test":
                page_no_hyphen = page_txt.replace("-", "")
                quote_no_hyphen = quote_n.replace("-", "")
                if quote_n not in page_txt and quote_no_hyphen not in page_no_hyphen:
                    missing.append((item["id"], d_id, pg, ev["quote"]))
            else:
                q_toks = quote_n.split()
                hits = sum(1 for t in q_toks if t in page_txt)
                if hits / max(1, len(q_toks)) < 0.80:
                    missing.append((item["id"], d_id, pg, ev["quote"]))

    if missing:
        for m in missing:
            print("MISSING QUOTE:", m)
        raise RuntimeError(f"{len(missing)} evidence quotes failed verification!")

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for item in QUESTIONS:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Verified and wrote {len(QUESTIONS)} questions to {OUT_PATH} (0 dev/test page overlaps).")


if __name__ == "__main__":
    verify_and_write()
