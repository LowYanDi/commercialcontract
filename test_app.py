"""
test_app.py  (Member 3): automated test of the Streamlit interface.

Runs app.py headlessly with Streamlit's AppTest and checks the main user flows.
Run from the 04_Prototype folder:

    python test_app.py              # checks that do not need the embedding model
    python test_app.py --semantic   # also checks the similarity fallback (downloads all-MiniLM-L6-v2)

Settings: DMS_DB (path to contracts.db) and DMS_ROOT (project folder) as for the app.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent / "app.py")
WITH_SEMANTIC = "--semantic" in sys.argv
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))


def new_app():
    at = AppTest.from_file(APP, default_timeout=180).run()
    if at.exception:
        raise RuntimeError(str(at.exception))
    at.sidebar.radio(key="navigation").set_value("Advanced Search").run()
    return at


def search(at, label, query, split="all"):
    at.selectbox[0].set_value(label)
    at.text_input[0].set_value(query)
    at.selectbox[1].set_value(split)
    at.button[0].click()
    return at.run()


def no_error(at):
    return not at.exception


overview = AppTest.from_file(APP, default_timeout=180).run()
check("Overview starts without errors", no_error(overview))
check("Overview is default navigation", overview.sidebar.radio(key="navigation").value == "Overview")
check("Recent documents section exists", any("Recent documents" in m.value for m in overview.markdown))
# A quick action uses the same native navigation state as the sidebar.
overview.button(key="overview_library").click().run()
check("Overview quick action opens Contract Library", no_error(overview) and overview.sidebar.radio(key="navigation").value == "Contract Library")
overview.sidebar.radio(key="navigation").set_value("Upload Contract").run()
check("Upload Contract view opens", no_error(overview))
at = new_app()
check("Advanced Search starts without errors", no_error(at))
check("Default source is the NER model", at.radio(key="search_source").value == "ner_model", str(at.radio(key="search_source").value))
check("NER source offers 4 labels plus all-entity and full-text search", len(at.selectbox[0].options) == 6, str(len(at.selectbox[0].options)))

at = search(at, "AGREEMENT_TYPE", "supply agreement")
check("Exact search: agreement type 'supply agreement'",
      no_error(at) and any("Exact match" in s.value for s in at.success) and len(at.expander) > 0,
      at.success[0].value if at.success else "")

at = search(at, "JURISDICTION", "state of new york", "development")
check("Exact search with development split", no_error(at) and any("Exact match" in s.value for s in at.success))

at = search(at, "AGREEMENT_DATE", "2014")
check("Exact search: bare year on a date label", no_error(at) and any("Exact match" in s.value for s in at.success))

at = search(at, "AGREEMENT_DATE", "15 March 1801")
check("No result for a date that does not exist", no_error(at) and len(at.error) == 1)

at = search(at, "AGREEMENT_TYPE", "   ")
check("Blank query shows a warning", no_error(at) and any("type something" in w.value for w in at.warning))

at = search(at, "CONTRACT_PARTY", "escrow")
next(t for t in at.toggle if t.label == "Show highlighted PDF pages").set_value(True).run()
captions = [c.value for c in at.caption if "NER offsets" in c.value]
check("Offset-based PDF highlighting", no_error(at) and bool(captions), captions[0] if captions else "no caption")

at.radio(key="search_source").set_value("cuad_reference").run()
check("Switch to CUAD reference entities (7 labels plus 2 search modes)", no_error(at) and len(at.selectbox[0].options) == 9)

if WITH_SEMANTIC:
    at = new_app()
    at = search(at, "AGREEMENT_TYPE", "product supply contract")
    check("Similarity fallback: 'product supply contract'",
          no_error(at) and any("No exact match" in w.value for w in at.warning) and len(at.expander) > 0)
    at = search(at, "AGREEMENT_TYPE", "office chair")
    check("No result for an unrelated query", no_error(at) and len(at.error) == 1)

print("\nINTERFACE TEST RESULTS")
print("-" * 78)
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail[:60]}]" if detail and not ok else ""))
passed = sum(ok for _, ok, _ in results)
print("-" * 78)
print(f"{passed} of {len(results)} checks passed")
sys.exit(0 if passed == len(results) else 1)
