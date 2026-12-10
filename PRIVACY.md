# Orda — public demo privacy notice

This notice covers the public demo of Orda, the Leiden Larpers solution for OneGov Hackathon #3 (Challenge 3), hosted on Streamlit Community Cloud. It does not cover copies you run yourself.

- **Only synthetic example data.** The demo works with two synthetic datasets: DUO's Synthetic Dutch Homicide Monitor (CC BY 4.0) and an artificial students dataset. Uploading your own data is switched off. Do not enter personal data anywhere in the demo.
- **Session-only application data.** Your rules, results and the audit log are held in server-side memory associated with your Streamlit session; the app does not intentionally persist them to disk. Closing the tab ends your interaction, but server-side session cleanup may not be immediate. Downloads go straight to your own computer.
- **Your name** is only used to greet you on screen. It is never saved, logged, exported or sent to the AI.
- **AI rule assistant (optional).** The demo has no API key of its own. If you want to try the assistant, paste your own GreenPT key; it is kept in memory for your session only and only sent to GreenPT (EU-hosted). The assistant receives column names and types, your own rule texts and counts from the checks (counts below 10 hidden). It also receives missingness summaries and user-entered lookup tables/aliases; frequent category labels (at least 10 occurrences) are shared only if you opt in. It never receives data rows. Do not enter sensitive information in rule texts or lookup tables.
- **Hosting.** Streamlit Community Cloud is run by Snowflake Inc. in the United States and keeps standard server logs, such as IP addresses. See Streamlit's privacy policy. The app itself sends no usage statistics (`gatherUsageStats = false`).
- **Limits.** To keep the shared server available, the demo caps generated rows at 50,000 for Fast and 10,000 for Hybrid or Max fidelity, and runs one slow-mode job at a time.

For your own or real data, run the app on your own computer or inside your organisation (see the README). The source code is open under EUPL-1.2.
