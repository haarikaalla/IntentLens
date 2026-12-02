Dear Editors of User Modeling and User-Adapted Interaction,

Please consider the enclosed manuscript, "Ask, Act or Stay Silent: Decision Geometry, Fatigue-Aware and User-Adaptive Clarification, and a No-Information Audit of Proactive GUI Assistance", for publication as an original research article.

Proactive assistants that observe screen activity must decide whether to act, ask the user a clarification question, or stay silent. The manuscript treats this as a user-modelling decision problem. It contributes (i) a value-of-information identity that explains why help-need predictors struggle to beat the simple policy of always asking; (ii) a boundary-local bound linking calibration error to decision cost; (iii) fatigue-aware and attention-budgeted clarification policies with explicit conditions under which "always ask" stops being optimal; (iv) a Thompson-sampling policy that learns an individual user's responsiveness from partial feedback, with a regret bound, together with a proof that a greedy learner can stop asking forever; and (v) recording- and participant-level risk control. We apply these tools to reported help models on the GUIDE benchmark: three of four do not beat always asking under the reported costs.

The work fits the journal's scope in adaptive user interfaces and agents, user models of preferences and responsiveness, and responsible adaptation. We are explicit about its limits. The evidence is offline. The user-dependent parameters (response probability, question cost and fatigue) are assumptions, analysed for sensitivity. We include a pre-specified Wizard-of-Oz protocol to measure them and no claim of user benefit is made. Some real-data analyses (paired tests on per-example probabilities) are pending regeneration of saved predictions; the code for them is released and tested.

All code, an open-source Python package with tests, and a one-command reproduction script are available at https://github.com/haarikaalla/IntentLens. The manuscript builds on the author's earlier IntentLens evaluation (software release); it has not been published or submitted elsewhere.

Suggested reviewers: to be provided in the submission system.

Sincerely,
Haarika Alla
Independent researcher, India
haarika.alla@siemens.com
