# TGPCET AI Chatbot — Cloud deployment edition

Streamlit + OpenAI + ChromaDB RAG chatbot. The repository does not contain official TGPCET records; add authorized, current college documents before indexing.

## 1. Add college documents

Place files in `documents/<department>/`. Supported: PDF, DOCX, TXT, MD. Examples:
- `documents/AIML/AIML_Syllabus.pdf`
- `documents/MBA/MBA_Syllabus.pdf`
- `documents/Diploma/Diploma_Information.pdf`
- `documents/college_info/Academic_Calendar.pdf`

Scanned PDFs need OCR before ingestion.

## 2. Prepare locally (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set your OpenAI API key. Keep `.env` private; never upload it to GitHub.

```powershell
python ingest.py
streamlit run app.py
```

The ingestion step creates `vector_database/`. Test questions and verify answers and source citations locally before publishing.

## 3. Deploy to Streamlit Community Cloud

1. Create a GitHub repository and upload the project files. Include the populated `vector_database/` folder if it is small enough for GitHub. Do not upload `.env`, API keys, private student records or confidential documents.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app**, choose the repository, branch, and `app.py` as the main file.
4. In **Advanced settings → Secrets**, add:

```toml
OPENAI_API_KEY = "your-real-api-key"
CHAT_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
```

5. Deploy. Streamlit will provide the public `*.streamlit.app` URL after a successful build.

## Important deployment notes

- This app uses OpenAI for both chat and embeddings. API usage may incur charges; set usage limits in your OpenAI account.
- ChromaDB is stored on the app filesystem. Streamlit Community Cloud local storage is not a durable database; redeploys/restarts may require rebuilding or restoring the index. For a production deployment, use a hosted persistent vector database or a supported persistent volume.
- A cloud app cannot access Ollama running on your personal computer. This version no longer depends on local Ollama.
- The project archive originally contained no official TGPCET knowledge documents. The chatbot will not know college-specific facts until you add verified documents and run ingestion.
- A public app URL is not created until you deploy it from your own GitHub/Streamlit account. Do not share your API key in chat.
