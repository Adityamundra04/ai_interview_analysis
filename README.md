

You are a senior software engineer and DAA expert. Generate a COMPLETE working project with FULL folder structure and EVERY file for a college-level DAA project. Project Title: AI Interview Cheating Pattern Detector Goal: Build a Streamlit-based system that detects suspicious coding inter

pasted

18 May

Check available skills
Check available skills
Now let me generate the complete project, file by file.


Created 17 files
Created 17 files

Creating requirements.txt
requirements.txt

Creating README.md
README.md

Creating algorithms/rabin_karp.py
rabin_karp.py

Creating algorithms/sliding_window.py
sliding_window.py

Creating algorithms/dynamic_programming.py
dynamic_programming.py

Creating algorithms/trie_detector.py
trie_detector.py

Creating algorithms/greedy_score.py
greedy_score.py

Creating algorithms/graph_cluster.py
graph_cluster.py

Creating algorithms/__init__.py
__init__.py

Creating simulator/candidate_simulator.py
candidate_simulator.py

Creating simulator/typing_simulator.py
typing_simulator.py

Creating simulator/event_generator.py
event_generator.py

Creating simulator/__init__.py
__init__.py

Creating utils/data_generator.py
data_generator.py

Creating utils/visualizer.py
visualizer.py

Creating utils/helper.py
helper.py

Creating utils/__init__.py
__init__.py
Done
Now the main app.py — the big one:


Creating app.py - main Streamlit application
Creating app.py - main Streamlit application

Creating app.py - main Streamlit application
app.py
Done
Now let's create the data directory and run the project to verify it works:


Ran 3 commands
Ran 3 commands


You are out of free messages until 4:20 AM
Get more



Claude is AI and can make mistakes. Please double-check responses.
Readme · MD
Copy

🕵️ AI Interview Cheating Pattern Detector
A college-level DAA mini-project that detects suspicious coding interview behavior using classical Data Structures and Algorithms — no ML models, no external APIs.

📁 Project Structure
AI_INTERVIEW_CHEATING_DETECTOR/
│
├── app.py                        # Main Streamlit application
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── algorithms/
│   ├── rabin_karp.py             # String pattern matching (copy-paste detection)
│   ├── sliding_window.py         # Typing speed burst detection
│   ├── dynamic_programming.py    # LCS-based code similarity
│   ├── trie_detector.py          # Keyword frequency tracking
│   ├── greedy_score.py           # Suspicion score calculator
│   └── graph_cluster.py          # Graph-based candidate clustering
│
├── simulator/
│   ├── candidate_simulator.py    # Generates fake candidate profiles
│   ├── typing_simulator.py       # Simulates typing event streams
│   └── event_generator.py        # Generates tab-switch / copy-paste events
│
├── utils/
│   ├── data_generator.py         # Top-level data generation orchestrator
│   ├── visualizer.py             # Matplotlib/Plotly chart builders
│   └── helper.py                 # Shared utility functions
│
└── data/
    └── sample_candidates.json    # Auto-generated candidate data (created at runtime)
🧠 DAA Algorithms Used
Algorithm	File	Purpose	Time Complexity
Rabin-Karp	rabin_karp.py	Detects copied code snippets by hash-matching windows	O(n + m) average
Sliding Window	sliding_window.py	Detects abnormal typing speed bursts	O(n)
Dynamic Programming (LCS)	dynamic_programming.py	Measures code similarity between submissions	O(m × n)
Trie	trie_detector.py	Tracks frequency of suspicious keywords in code	O(L) per insert/search
Greedy Score	greedy_score.py	Computes weighted suspicion score greedily	O(k)
Graph Clustering	graph_cluster.py	Groups candidates by similarity using BFS	O(V + E)
🔬 Algorithm Details
1. Rabin-Karp String Matching
Where used: Copy-paste detection page
How: Computes rolling hash of code windows; flags matches against a "solution bank"
Complexity: O(n + m) average, O(nm) worst case
2. Sliding Window
Where used: Typing speed burst detection
How: Maintains a fixed-size window over keystroke timestamps; alerts on average WPM > threshold
Complexity: O(n) time, O(w) space where w = window size
3. Dynamic Programming (LCS)
Where used: Code similarity comparison between candidates
How: Builds DP table for Longest Common Subsequence of two code strings
Complexity: O(m × n) time and space
4. Trie
Where used: Keyword tracking (e.g., detecting Google/Stack Overflow terms in code)
How: Inserts interview-answer keywords; tracks frequency of each prefix path
Complexity: O(L) per operation where L = keyword length
5. Greedy Algorithm
Where used: Final suspicion score calculation
How: Greedily assigns weights to signals (copy-paste > typing burst > tab-switch) and sums
Complexity: O(k) where k = number of signal types
6. Graph Clustering (BFS)
Where used: Candidate similarity clustering
How: Builds adjacency graph where edge = similarity > threshold; BFS finds connected components
Complexity: O(V + E) where V = candidates, E = similar pairs
🚀 How to Run
bash
# 1. Clone or download the project
cd AI_INTERVIEW_CHEATING_DETECTOR

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
Open your browser to http://localhost:8501

🖥️ UI Pages
Dashboard — Overview cards, suspicion leaderboard, cluster map
Candidate Analysis — Deep-dive per candidate: typing graph, code diff, score breakdown
Algorithm Visualizer — Step-by-step visualization of each DAA algorithm
Simulation Panel — Run a live interview simulation and watch events fire
About Project — DAA explanations, complexity tables, workflow diagram
📊 Project Workflow
┌─────────────────────────────────────┐
│         Data Generation Layer        │
│  (candidate_simulator + event_gen)   │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│          Algorithm Layer             │
│  Rabin-Karp  │  Sliding Window      │
│  DP (LCS)   │  Trie                 │
│  Greedy     │  Graph BFS            │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│          Scoring Layer               │
│   Greedy Score → Suspicion %        │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│          Streamlit UI Layer          │
│  Dashboard │ Analysis │ Visualizer  │
└─────────────────────────────────────┘
👨‍💻 Tech Stack
Frontend: Streamlit
Backend: Pure Python 3.10+
Visualization: Plotly, Matplotlib, Pandas
Data: Locally generated (no external downloads)
📝 Notes
All data is synthetically generated — no real candidates
No database, no login, no cloud
Designed as a DAA demonstration project
Each algorithm is independently runnable and testable
