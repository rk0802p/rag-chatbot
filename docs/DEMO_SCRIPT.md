# Live Demo Script (60-Second Walkthrough)

1. **Launch locally** (zero API keys required):
   ```powershell
   .venv\Scripts\streamlit.exe run frontend.py --server.headless true
   ```
2. **One-click sample PDF load** (`docs/assets/demo_1_sample_load.png`):
   - In the sidebar under **Or try a bundled sample PDF**, select `ragas_paper.pdf` (or `nist_csf2_excerpt.pdf`) and click **Try a sample PDF**.
   - PyMuPDF extracts pages and chunks them (`1200` chars / `225` overlap), indexing `58` vectors into FAISS + BM25.
3. **Grounded Q&A + page preview** (`docs/assets/demo_2_grounded_qa_preview.png`):
   - Ask: *"How does RAGAS evaluate faithfulness?"*
   - Inspect the inline `p.6` / `p.7` citation chips, `Mode: hybrid | Model: builtin-extractive-synthesizer` metadata badge, and expand **View 4 Source Citations** -> **Preview Page 7** to render the PDF page with snippet highlighting.
4. **Honest abstention gate** (`docs/assets/demo_3_abstention_gate.png`):
   - Ask an out-of-domain question: *"What is the current stock price of Nvidia?"*
   - The dev-calibrated answerability gate (`0.65`) rejects the low-confidence retrieval (`0.627 < 0.65`) and displays the `Abstention gate:` reason instead of hallucinating.
