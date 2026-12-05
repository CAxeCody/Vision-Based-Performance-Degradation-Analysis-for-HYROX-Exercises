"""Small reviewed source catalog, paraphrased rather than scraped at runtime."""

SOURCES = [
    dict(id="CF_WALL_BALL", kind="coaching_guidance", reviewed="2026-11-19",
         title="CrossFit: The Wall-Ball Shot",
         url="https://www.crossfit.com/essentials/the-wall-ball",
         guidance="Leg and hip drive contributes to the subsequent upper-body throw. Inspect the transition between rising and the throw.",
         limit="Qualitative coaching guidance, not a validated numeric timing threshold or a HYROX judging rule."),
    dict(id="CF_RETURN", kind="coaching_guidance", reviewed="2026-11-19",
         title="CrossFit: Functionality and Wall Ball",
         url="https://www.crossfit.com/essentials/functionality-and-wall-ball",
         guidance="Receiving the returning ball and moving into the next squat are connected parts of the repeated movement.",
         limit="Actual catch/release/contact requires ball observations. Pose-only recovery duration is not catch timing."),
    dict(id="QEVD", kind="research", reviewed="2026-11-19",
         title="What to Say and When to Say it: Live Fitness Coaching as a Testbed for Situated Interaction",
         url="https://arxiv.org/abs/2407.08101",
         guidance="Evaluate motion feedback against actual events and the time at which feedback is appropriate.",
         limit="Fitness feedback research; not a Wall Ball quality ground truth."),
    dict(id="BOT_FEEDBACK", kind="preprint", reviewed="2026-11-19",
         title="BoT-Feedback: Grounding Multimodal Reasoning in Biomechanical Evidence for Explainable Human Action Feedback",
         url="https://arxiv.org/abs/2610.06972",
         guidance="Structured kinematic evidence and temporal alignment can be supplied to multimodal feedback generation.",
         limit="2026 preprint; its reported results do not validate this project's 2D proxies or Wall Ball feedback."),
]
