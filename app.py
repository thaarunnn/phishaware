"""
app.py  -  PhishAware: AI Phishing Message Checker (Streamlit website)
----------------------------------------------------------------------
Community Service Project (CSP), Department of AIML, Batch 37, 2026-27
"AI-Based Phishing Message Detection and Cyber Safety Awareness for Local Communities"

Pages: Home | Check Message | Scam Awareness | Safety Tips | About Project

Run:   streamlit run app.py
(train the model first with:  python train_model.py)
"""

import json
from pathlib import Path

import streamlit as st

from phish_utils import MODEL_PATH, analyse_message, highlight_message, load_model

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PhishAware | AI Phishing Message Checker",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
:root { --navy:#0a1628; --card:#12233f; --card2:#0f1d35; --cyan:#22d3ee; --blue:#3b82f6;
        --text:#e6edf7; --muted:#9fb3cf; --red:#f87171; --green:#34d399; --amber:#fbbf24; }
html, body, [class*="css"] { font-size: 17px; }
.block-container { padding-top: 3.2rem; max-width: 1150px; }
header[data-testid="stHeader"] { background: transparent; height: 2.4rem; }
h1, h2, h3 { color: var(--text); letter-spacing: .2px; }
.brand { display:flex; align-items:center; gap:.7rem; margin-bottom:.4rem; }
.brand .logo { font-size:2rem; }
.brand .name { font-size:1.55rem; font-weight:800; color:var(--text); }
.brand .name span { color: var(--cyan); }
.brand .tag { color: var(--muted); font-size:.9rem; }
.hero { background: linear-gradient(135deg,#0f2a52 0%,#0a1628 70%); border:1px solid #1e3a66;
        border-radius:18px; padding:2rem 2rem 1.6rem; margin:.6rem 0 1.2rem; }
.hero h1 { font-size:2.1rem; margin:0 0 .6rem; line-height:1.25; color: var(--text) !important; }
.hero h1 span { color: var(--cyan) !important; }
.hero h1 span { color: var(--cyan); }
.hero p { color: var(--muted); font-size:1.08rem; max-width: 760px; }
.card { background: var(--card); border:1px solid #1e3a66; border-radius:14px; padding:1.1rem 1.2rem;
        height:100%; margin-bottom: .8rem; }
.card h4 { margin:.1rem 0 .45rem; color: var(--cyan); font-size:1.08rem; }
.card p, .card li { color: var(--text); font-size:.98rem; line-height:1.55; }
.card .muted { color: var(--muted); }
.pill { display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.78rem; font-weight:700;
        margin-right:.35rem; }
.pill.critical { background:#7f1d1d; color:#fecaca; } .pill.high { background:#7c2d12; color:#fed7aa; }
.pill.medium { background:#78350f; color:#fde68a; } .pill.low { background:#1e3a8a; color:#bfdbfe; }
.verdict { border-radius:16px; padding:1.2rem 1.4rem; margin:.4rem 0 1rem; }
.verdict.bad { background:#3b0d16; border:2px solid var(--red); }
.verdict.good { background:#062b22; border:2px solid var(--green); }
.verdict .big { font-size:1.6rem; font-weight:800; }
.verdict.bad .big { color: var(--red); } .verdict.good .big { color: var(--green); }
.verdict p { margin:.4rem 0 0; color: var(--text); }
.msgbox { background: var(--card2); border:1px solid #1e3a66; border-radius:12px; padding:1rem 1.1rem;
          line-height:1.8; font-size:1.02rem; word-wrap:break-word; }
mark.hl-rule { background:#f97316; color:#111; padding:.05rem .2rem; border-radius:4px; }
mark.hl-model { background:#fde047; color:#111; padding:.05rem .2rem; border-radius:4px; }
.legend { color: var(--muted); font-size:.85rem; margin-top:.4rem; }
.note { background:#0f2747; border-left:4px solid var(--cyan); padding:.8rem 1rem; border-radius:8px;
        color: var(--text); font-size:.95rem; margin: .6rem 0; }
.warn { background:#2a1d05; border-left:4px solid var(--amber); padding:.8rem 1rem; border-radius:8px;
        color: var(--text); font-size:.95rem; margin: .6rem 0; }
.step { display:flex; gap:.8rem; align-items:flex-start; margin:.45rem 0; }
.step .n { background: var(--blue); color:white; border-radius:50%; min-width:1.8rem; height:1.8rem;
           display:flex; align-items:center; justify-content:center; font-weight:700; }
.footer { color: var(--muted); font-size:.82rem; text-align:center; margin-top:2.2rem;
          border-top:1px solid #1e3a66; padding-top:.8rem; }
table.team { width:100%; border-collapse: collapse; }
table.team th, table.team td { border:1px solid #1e3a66; padding:.5rem .7rem; text-align:left; }
table.team th { background:#0f2747; color: var(--cyan); }
div.stButton > button { border-radius:10px; font-weight:700; padding:.55rem 1.2rem; }
div[data-testid="stTextArea"] textarea { font-size:1.02rem; }
@media (max-width: 640px) {
  .hero { padding:1.2rem 1rem; } .hero h1 { font-size:1.5rem; }
  .verdict .big { font-size:1.3rem; } html, body, [class*="css"] { font-size:16px; }
}
</style>
""",
    unsafe_allow_html=True,
)

PAGES = ["🏠 Home", "🔍 Check Message", "📚 Scam Awareness", "✅ Safety Tips", "ℹ️ About Project"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]
if "msg" not in st.session_state:
    st.session_state.msg = ""
if "result" not in st.session_state:
    st.session_state.result = None


def go_to(page):
    st.session_state.page = page


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading the AI model ...")
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data
def get_metrics():
    p = BASE / "model" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


try:
    BUNDLE = get_model()
    MODEL_ERROR = None
except Exception as e:  # model not trained yet
    BUNDLE, MODEL_ERROR = None, str(e)

# ---------------------------------------------------------------- header + nav
st.markdown(
    """<div class="brand"><div class="logo">🛡️</div>
    <div><div class="name">Phish<span>Aware</span></div>
    <div class="tag">AI Phishing Message Checker &amp; Cyber Safety Awareness</div></div></div>""",
    unsafe_allow_html=True,
)
st.segmented_control("Menu", PAGES, key="page", label_visibility="collapsed")
page = st.session_state.page or PAGES[0]


def card(title, body):
    st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


# ====================================================================== HOME
def page_home():
    st.markdown(
        """<div class="hero">
        <h1>Check a suspicious message <span>before you click, pay or reply.</span></h1>
        <p>PhishAware is a free student project that uses <b>Artificial Intelligence (Machine Learning)</b>
        to check SMS and chat messages for signs of spam and phishing. It also teaches simple
        cyber safety habits to protect your money and personal information.</p></div>""",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        st.button("🔍  Check a Message Now", type="primary", width="stretch",
                  on_click=go_to, args=(PAGES[1],))
    with c2:
        st.button("📚  Learn about common scams", width="stretch",
                  on_click=go_to, args=(PAGES[2],))

    st.markdown("### What is phishing?")
    a, b = st.columns(2)
    with a:
        card("In simple words",
             "<p><b>Phishing</b> is when a criminal sends a fake message pretending to be someone you trust "
             "(a bank, a company, a government office, or even a relative). The goal is to trick you into "
             "<b>sharing an OTP, PIN or password</b>, <b>clicking a dangerous link</b>, or <b>sending money</b>.</p>"
             "<p class='muted'>When it happens by SMS it is often called <i>smishing</i> (SMS + phishing).</p>")
    with b:
        card("A typical fake message looks like this",
             "<p style='font-family:monospace;background:#0f1d35;padding:.6rem;border-radius:8px'>"
             "Dear Customer, your bank KYC has expired. Your account will be BLOCKED today. "
             "Update now: http://bank-kyc-update.xyz</p>"
             "<p class='muted'>Fear (\"blocked today\") + a strange link + a generic greeting = warning signs.</p>")

    st.markdown("### Why is cyber safety important?")
    x, y, z = st.columns(3)
    with x:
        card("💸 Money can be lost in seconds",
             "<p>One shared OTP or UPI PIN can let a criminal empty a bank account. Lost money is often very hard to recover.</p>")
    with y:
        card("📱 Everyone now uses digital payments",
             "<p>UPI, mobile banking and online shopping are part of daily life, including for people who are new to smartphones.</p>")
    with z:
        card("🧠 Awareness is the best protection",
             "<p>Most scams work by creating fear or excitement. Knowing the warning signs helps you stop and think.</p>")

    st.markdown("### How does PhishAware work?")
    st.markdown(
        """<div class="card">
        <div class="step"><div class="n">1</div><div>Copy the suspicious SMS or message and paste it into the <b>Check Message</b> page.</div></div>
        <div class="step"><div class="n">2</div><div>Our <b>machine learning model</b> (TF-IDF + Naive Bayes, trained on 5,160 real SMS messages) estimates how spam-like the message is.</div></div>
        <div class="step"><div class="n">3</div><div>Simple <b>safety rules</b> look for common Indian scam tricks such as OTP requests, KYC threats and short links.</div></div>
        <div class="step"><div class="n">4</div><div>You see a clear result, the risky words highlighted, and <b>what to do next</b>.</div></div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="warn">⚠️ <b>Important:</b> PhishAware is an awareness tool built by students. It can make mistakes. '
        "A \"Potentially Safe\" result is <b>not a guarantee</b>. Always verify through official channels before "
        "you click a link, share information or pay money.</div>",
        unsafe_allow_html=True,
    )


# ============================================================ CHECK MESSAGE
EXAMPLES = {
    "Fake KYC message": "Dear Customer, your bank KYC has expired. Your account will be blocked today. "
                        "Update KYC immediately at http://bank-kyc-update.xyz",
    "Prize / lottery SMS": "WINNER!! Your mobile number has won Rs 25,00,000 in a lucky draw. To claim your "
                           "prize call +91 98765 43210 now.",
    "OTP request": "Hello sir, I am calling from your bank. To stop the unauthorised transaction please "
                   "share the OTP you just received.",
    "Normal message": "Hi, are you coming to college tomorrow? Please bring the lab record also.",
}


def set_example(text):
    st.session_state.msg = text
    st.session_state.result = None


def clear_all():
    st.session_state.msg = ""
    st.session_state.result = None


def run_check():
    text = st.session_state.msg.strip()
    if not text:
        st.session_state.result = "EMPTY"
        return
    st.session_state.result = {"text": text, "res": analyse_message(text, BUNDLE)}


def fmt_prob(p):
    """Show probabilities honestly: never claim 0 % or 100 % certainty."""
    if p > 0.99:
        return "&gt;99%"
    if p < 0.01:
        return "&lt;1%"
    return f"{p:.0%}"


def page_check():
    st.markdown("## 🔍 Check a Message")
    st.markdown(
        "Paste the SMS, WhatsApp or e-mail text you received below and press **Check Message**. "
        "Do **not** paste your own OTP, PIN or passwords."
    )
    if MODEL_ERROR:
        st.error(f"The AI model is not available yet. {MODEL_ERROR}")
        return

    st.text_area(
        "Message to check", key="msg", height=170,
        placeholder="Example: Your account will be blocked today. Update your KYC at http://...",
    )
    b1, b2, _ = st.columns([1.2, 1, 2])
    with b1:
        st.button("Check Message", type="primary", width="stretch", on_click=run_check)
    with b2:
        st.button("Clear", width="stretch", on_click=clear_all)

    with st.expander("No message handy? Try an example"):
        cols = st.columns(len(EXAMPLES))
        for col, (name, text) in zip(cols, EXAMPLES.items()):
            with col:
                st.button(name, width="stretch", on_click=set_example, args=(text,), key=f"ex_{name}")

    out = st.session_state.result
    if out == "EMPTY":
        st.warning("Please paste a message first.")
        return
    if not out:
        return

    res = out["res"]
    prob = res["spam_probability"]
    signs = res["warning_signs"]
    st.markdown("---")
    st.markdown("### Result")

    if res["verdict"] == "suspicious":
        if res["reason"] == "model":
            why = (f"Our machine learning model found that this message looks very similar to known spam/scam "
                   f"messages (estimated spam probability <b>{fmt_prob(prob)}</b>).")
        else:
            why = (f"The machine learning model alone gave a spam probability of only <b>{fmt_prob(prob)}</b>, "
                   "but the message contains <b>strong scam warning signs</b> (listed below) that genuine "
                   "organisations do not use.")
        st.markdown(
            f"""<div class="verdict bad"><div class="big">⚠️ Suspicious / Potential Phishing</div>
            <p>{why}</p><p><b>Do not click any link, do not call the number, and do not share any OTP, PIN or
            personal details.</b></p></div>""",
            unsafe_allow_html=True,
        )
    else:
        extra = ""
        if signs:
            extra = " However, a few weak warning signs were found (see below), so still be careful."
        st.markdown(
            f"""<div class="verdict good"><div class="big">✅ Potentially Safe</div>
            <p>Our model did not find strong signs of spam or phishing (estimated spam probability
            <b>{fmt_prob(prob)}</b>).{extra}</p>
            <p>This is <b>not a guarantee</b>. If the message asks for money, an OTP or personal details,
            verify with the sender through an official phone number or website.</p></div>""",
            unsafe_allow_html=True,
        )

    m1, m2 = st.columns([1, 1])
    with m1:
        st.markdown("**Model confidence (spam probability)**")
        st.progress(min(max(prob, 0.0), 1.0), text=f"{fmt_prob(prob).replace('&gt;', '>').replace('&lt;', '<')} spam-like")
        if res["model_unsure"]:
            st.caption("The model is unsure about this message (probability close to 50%). Treat it with caution.")
        else:
            st.caption("Estimated by the Naive Bayes model. On our test data, messages given a high "
                       "probability really were spam about as often as the number suggests.")
    with m2:
        st.markdown("**How the decision was made**")
        st.markdown(
            f"- ML model decision: **{'Spam-like' if res['model_says_spam'] else 'Not spam-like'}**\n"
            f"- Warning signs found: **{len(signs)}**\n"
            f"- Final result decided by: **{'ML model' if res['reason'] == 'model' else 'Safety rules'}**"
        )

    st.markdown("**Your message with risky parts highlighted**")
    st.markdown(f'<div class="msgbox">{highlight_message(out["text"], res)}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="legend"><mark class="hl-rule">orange</mark> = matches a scam warning sign &nbsp; '
        '<mark class="hl-model">yellow</mark> = word the AI model strongly links with spam</div>',
        unsafe_allow_html=True,
    )

    if signs:
        st.markdown("**Warning signs found**")
        for s in sorted(signs, key=lambda s: ["critical", "high", "medium", "low"].index(s["risk"])):
            st.markdown(
                f'<div class="card" style="padding:.7rem 1rem"><span class="pill {s["risk"]}">{s["risk"].upper()}</span>'
                f'<b>{s["name"]}</b><br><span class="muted">{s["advice"]}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        """<div class="note"><b>What should I do?</b><br>
        • Do not click links or install apps from unknown messages.<br>
        • Never share OTP, UPI PIN, CVV, passwords or Aadhaar/PAN details.<br>
        • Contact your bank only through the number on your card, passbook or official website.<br>
        • If you have lost money, call the <b>National Cyber Crime Helpline 1930</b> immediately or report at
        <b>cybercrime.gov.in</b>.</div>""",
        unsafe_allow_html=True,
    )
    st.caption(
        "About this result: the model was trained on the public UCI SMS Spam Collection, which contains spam and "
        "legitimate messages. It detects spam-like and phishing-like text; it does not confirm that a message is a "
        "crime, and it cannot detect every type of online fraud."
    )


# ============================================================ AWARENESS
SCAMS = [
    ("💳 UPI payment scams",
     "<p>The scammer sends a <b>\"collect request\"</b> or a QR code and says you will <i>receive</i> money. "
     "When you enter your UPI PIN, money is actually <b>taken from</b> your account.</p>"
     "<p class='muted'>Remember: you never need your UPI PIN or a QR scan to <b>receive</b> money.</p>"),
    ("🏦 Fake bank messages",
     "<p>Messages claiming your account will be <b>blocked</b>, your <b>KYC has expired</b> or your card is "
     "suspended, with a link to \"update\" details. The link opens a fake website that steals your login.</p>"
     "<p class='muted'>Banks do not ask you to update KYC through links sent by SMS.</p>"),
    ("🔢 OTP fraud",
     "<p>A caller or message pretends to be from a bank, delivery company or telecom operator and asks for the "
     "<b>OTP</b> you just received. The OTP actually approves a payment or a login by the criminal.</p>"
     "<p class='muted'>An OTP is like a key to your account. Never share it with anyone.</p>"),
    ("🔗 Suspicious URLs",
     "<p>Fake links often use <b>short links</b> (bit.ly, tinyurl), <b>misspelt names</b> (\"sbi-kyc-update.xyz\"), "
     "or unusual endings like .xyz, .top or .live.</p>"
     "<p class='muted'>Type the official website address yourself instead of clicking a link.</p>"),
    ("💼 Fake job offers",
     "<p>\"Earn ₹3,000 per day from home by liking videos\" or \"part-time job, pay registration fee\". "
     "Victims are first paid small amounts, then asked to \"invest\" larger sums that are never returned.</p>"
     "<p class='muted'>Genuine employers do not ask you to pay to get a job.</p>"),
    ("🎁 Lottery and prize scams",
     "<p>\"Congratulations! You have won ₹25 lakh / a car / a phone.\" You are asked to pay a <b>tax, fee or "
     "delivery charge</b> to claim the prize.</p>"
     "<p class='muted'>If you did not enter a contest, you cannot win it.</p>"),
    ("🎭 Impersonation messages",
     "<p>Criminals pretend to be a <b>relative in trouble</b>, a <b>government officer</b>, the <b>electricity "
     "board</b> (\"power will be disconnected tonight\"), a <b>courier/customs</b> office or even the "
     "<b>police</b> (\"digital arrest\").</p>"
     "<p class='muted'>Government agencies do not arrest people over video calls or ask for payment by UPI.</p>"),
]


def page_awareness():
    st.markdown("## 📚 Cyber Safety Awareness")
    st.markdown("Learn the most common message-based scams seen in India and how to recognise them.")
    for i in range(0, len(SCAMS), 2):
        cols = st.columns(2)
        for col, item in zip(cols, SCAMS[i:i + 2]):
            with col:
                card(*item)

    st.markdown("### 🔐 How to protect your personal and financial information")
    card(
        "Simple habits that keep you safe",
        "<ul>"
        "<li>Keep your <b>OTP, UPI PIN, ATM PIN, CVV and passwords</b> secret, even from family members and \"bank staff\".</li>"
        "<li>Do not share photos of your <b>Aadhaar, PAN, bank passbook or cards</b> with unknown people.</li>"
        "<li>Install apps only from the <b>official app store</b>. Never install APK files or screen-sharing apps "
        "(AnyDesk, TeamViewer) when a stranger asks.</li>"
        "<li>Turn on <b>SMS/e-mail alerts</b> for every bank transaction and check them.</li>"
        "<li>Set a <b>daily UPI transaction limit</b> in your payment app.</li>"
        "<li>Use a <b>screen lock</b> on your phone and do not save passwords in notes or messages.</li>"
        "<li>If you are unsure, <b>pause</b>. Ask a trusted family member, or call your bank's official number.</li>"
        "</ul>",
    )


# ============================================================ SAFETY TIPS
TIPS = [
    ("🚫 Never share OTPs or UPI PINs", "No bank, UPI app, company or government officer will ever ask for them."),
    ("🔗 Avoid clicking unknown links", "Open websites by typing the official address yourself."),
    ("📞 Verify the sender", "Call back using the number printed on your card, passbook or the official website, "
                            "not the number in the message."),
    ("🏦 Never share banking credentials", "Net-banking user ID, passwords, card numbers and CVV are only for you."),
    ("⏳ Do not act in a hurry", "Scammers create panic (\"blocked in 2 hours\"). Take time to check."),
    ("📲 Do not install apps on request", "Never install screen-sharing apps or APK files because a caller asked you to."),
    ("💰 You never pay to receive", "Prizes, refunds and jobs that need a fee first are scams."),
    ("👨‍👩‍👧 Talk to family", "Share these tips with elders and children. Many victims are first-time smartphone users."),
]


def page_tips():
    st.markdown("## ✅ Safety Tips")
    for i in range(0, len(TIPS), 2):
        cols = st.columns(2)
        for col, (t, d) in zip(cols, TIPS[i:i + 2]):
            with col:
                card(t, f"<p>{d}</p>")

    st.markdown("### 🚨 Report suspected cybercrime through official channels")
    card(
        "Official reporting options (India)",
        "<ul>"
        "<li><b>National Cyber Crime Helpline: 1930</b> (call immediately if money has been lost; quick reporting "
        "improves the chance of stopping the transfer).</li>"
        "<li><b>National Cyber Crime Reporting Portal:</b> cybercrime.gov.in</li>"
        "<li><b>Chakshu</b> on the <b>Sanchar Saathi</b> portal (sancharsaathi.gov.in) of the Department of "
        "Telecommunications: report suspected fraud calls, SMS and WhatsApp messages.</li>"
        "<li><b>Your bank:</b> call the official customer-care number to block your card / UPI / account.</li>"
        "<li><b>Nearest police station</b> (cyber cell) for a written complaint.</li>"
        "</ul><p class='muted'>Please verify current numbers and websites from official government sources.</p>",
    )


# ============================================================ ABOUT
def page_about():
    st.markdown("## ℹ️ About the Project")
    card(
        "Project Title",
        "<p><b>AI-Based Phishing Message Detection and Cyber Safety Awareness for Local Communities</b></p>"
        "<p class='muted'>Community Service Project (CSP), Course Code 2514AM5001 · Academic Year 2026–2027 · Batch 37</p>",
    )
    a, b = st.columns(2)
    with a:
        card(
            "Department",
            "<p>Department of Artificial Intelligence and Machine Learning<br>School of Computing<br>"
            "Vel Tech Rangarajan Dr. Sagunthala R&amp;D Institute of Science and Technology, Avadi, Chennai</p>"
            "<p class='muted'>Domain: Artificial Intelligence and Machine Learning – Cybersecurity</p>",
        )
    with b:
        card(
            "Team Members",
            """<table class="team"><tr><th>Name</th><th>VTU No.</th><th>Register No.</th></tr>
            <tr><td>THARUN.S</td><td>VTU31115</td><td>25UEAM0060</td></tr>
            <tr><td>MITHISH.D</td><td>VTU30774</td><td>25UEAM0042</td></tr></table>""",
        )
    card(
        "Project Objective",
        "<ul><li>Help ordinary people in local communities identify suspicious SMS, spam and phishing messages.</li>"
        "<li>Apply a real machine learning model (TF-IDF + Multinomial Naive Bayes) to a social problem.</li>"
        "<li>Spread awareness about UPI fraud, OTP fraud, fake bank messages, fake jobs and other common scams.</li>"
        "<li>Encourage people to report cybercrime through official channels.</li></ul>",
    )
    c, d = st.columns(2)
    with c:
        card(
            "Technology Used",
            "<ul><li><b>Python</b> – programming language</li><li><b>Streamlit</b> – website</li>"
            "<li><b>scikit-learn</b> – TF-IDF features and Multinomial Naive Bayes</li>"
            "<li><b>Pandas &amp; NumPy</b> – data processing</li><li><b>Matplotlib</b> – evaluation charts</li>"
            "<li><b>Joblib</b> – saving the trained model</li></ul>",
        )
    with d:
        m = get_metrics()
        if m:
            t = m["test_metrics"]
            card(
                "Model Performance (unseen test set)",
                f"<p>Dataset: UCI SMS Spam Collection – {m['after_dedup_counts'].get('ham', 0) + m['after_dedup_counts'].get('spam', 0)} "
                f"unique messages ({m['n_train']} train / {m['n_test']} test)</p>"
                f"<ul><li>Accuracy: <b>{t['accuracy']:.2%}</b></li><li>Precision (spam): <b>{t['precision']:.2%}</b></li>"
                f"<li>Recall (spam): <b>{t['recall']:.2%}</b></li><li>F1-score (spam): <b>{t['f1']:.4f}</b></li>"
                f"<li>ROC-AUC: <b>{t['roc_auc']:.4f}</b></li></ul>",
            )
    st.markdown(
        '<div class="warn"><b>Limitations:</b> The model learned from an English SMS dataset collected around 2011 '
        "that labels messages as <i>spam</i> or <i>legitimate</i>. It is a spam/phishing-style detector, not a "
        "confirmed fraud detector. It may miss new scam styles and messages in Tamil, Hindi or other languages, "
        "and it may occasionally flag a genuine message. Extra safety rules were added for common Indian scam "
        "patterns, but no tool can detect every fraud.</div>",
        unsafe_allow_html=True,
    )


{
    PAGES[0]: page_home,
    PAGES[1]: page_check,
    PAGES[2]: page_awareness,
    PAGES[3]: page_tips,
    PAGES[4]: page_about,
}.get(page, page_home)()

st.markdown(
    '<div class="footer">PhishAware · Community Service Project, Dept. of AIML, Batch 37 (2026–27) · '
    "THARUN.S &amp; MITHISH.D · For awareness only – always verify through official channels.</div>",
    unsafe_allow_html=True,
)
