from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=60).run()
print("exceptions:", [e.value for e in at.exception], "| errors:", [e.value for e in at.error])
print("metrics:", [(m.label, m.value) for m in at.metric])
