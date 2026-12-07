# SearchPro Research Agent 🤖

An AI-powered research assistant that generates comprehensive reports using a multi-agent system.

## Features

- 🔍 Multi-agent research system (Researcher, Analyst, Writer)
- 🌐 SearXNG search results enriched with extracted Markdown page content
- 📊 Real-time progress tracking
- 💾 SQLite cache keyed by normalized topic hash; repeated topics return without an LLM call
- 📝 Export reports in Markdown or Plain Text
- 🔄 Access to previous research history
- 📄 Upload PDFs, extract text from every page, and download the extracted text

## Requirements

- Python 3.8+
- Google API Key with Gemini API access
- Git
### Dependencies 
- streamlit (1.28.0 and above)
- langchain (0.1.0 and above)
- langchain-google-genai (1.0.0 and above)
- langgraph (0.1.0 and above)
- pypdf (5.0.0 and above)
- sqlite3 (optional)

 👉 Full description of dependencies provided in the requirements.txt file 


## Installation

1. Clone the repository:
```bash
git clone https://github.com/rxshoumoun/searchpro.git
cd searchpro
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Start the SearXNG Docker container with JSON output enabled (see the
   `searxng-service` configuration), and set `SEARXNG_URL` if it is not
   available at `http://localhost:8080`. In PowerShell, for example:

   ```powershell
   $env:SEARXNG_URL = "http://localhost:8080"
   ```

4. Run the application:
```bash
streamlit run main.py
```

## Usage

1. Enter your Google API key in the sidebar
2. Optionally upload a PDF to view and download its extracted text
3. Input your research topic
4. Click "Run Research"
5. Wait for all three phases to complete
6. Download your report in preferred format

## Project Structure

```
searchpro/
├── main.py           # Main application
├── agents.py         # AI agents implementation
├── database.py       # Database operations
├── documentation.py  # App documentation
├── styles.py         # UI styling
└── utils.py         # Helper functions
```

## Contributing

Pull requests are welcome. For major changes, please open an issue first.

---
Made with ❤️ by **Rohan Jadhav**
