# Stance acquisition and opinion dynamics on Reddit and other platforms without retweets (2019-2026)

Verification legend used on every finding:
- **[P]** = I opened the primary page / PDF in this session and the claim is taken from it.
- **[S]** = taken from a search-engine result summary of the primary page; the page itself was not opened. Treat numbers as needing a check before they go into a paper.

Author lists that the search results did not show and that I filled in from memory (check before citing): Weld, Glenski, Althoff (arXiv 2102.08537); Stefanov, Darwish, Atanasov, Nakov (arXiv 1907.01260); Andrews & Bishop (D19-1178); the ICWSM venue/year of the Weld et al. paper. Several arXiv IDs starting 26xx are 2026 preprints seen only in search summaries, except 2603.07509 and 2603.11253, which I opened.

Flags requested by the user:
- **[US-only]** = data or labels are US-politics only.
- **[NEG]** = method relies on a contrastive / negative-sampling objective.
- **[NEG?]** = likely uses negatives, but I could not confirm it in this session.

---

## 1. Endorsement substitutes on Reddit: what replaces the retweet?

### Takeaway
Nobody has found a Reddit signal as clean as the retweet. The literature uses five substitutes, in decreasing order of how well they are validated: (a) **where a user posts** (subreddit participation / community embeddings), (b) **self-declared flair**, (c) **reply edges with an agree/disagree sign**, (d) **comment score as the community's reaction**, and (e) **shared links / news domains**. The first two work well but only give a coarse, mostly static, mostly US left-right position; the reply-sign signal is the only one that works *inside* a single subreddit such as r/ukpolitics, and it is noisy (about 64% accuracy on three classes).

### Cited Findings

**(a) Subreddit participation / community embeddings**

- **Martin, "community2vec: Vector representations of online communities encode semantic relationships", NLP+CSS workshop at ACL 2017.** Signal: user co-occurrence between subreddits. Method: a symmetric subreddit-by-subreddit matrix counting users who commented at least 10 times in each, factorised with GloVe; t-SNE on the result shows clusters of similar subreddits. GloVe is a co-occurrence regression, so no sampled negatives. [S] — [ACL Anthology W17-2904](https://preview.aclanthology.org/moar-dois/W17-2904.pdf); description of the method in [EMNLP Findings 2024.586](https://aclanthology.org/2024.findings-emnlp.586.pdf)
- **Waller & Anderson, "Quantifying social organization and political polarization in online platforms", Nature 600:264-268, 2021.** Signal: which communities each user comments in. Data: 5.1 billion comments, 10,000 communities, 14 years. Method: a "neural embedding" of communities from aggregate behaviour, then social dimensions (partisan, age, gender, affluence) read off as axes. Finding relevant to us: **individual-level polarization is rare**; the 2016 system-level shift was driven mainly by new and newly political users, not by existing users moving; polarization is unrelated to prior activity on the platform and is aligned in time with external events. [P for the abstract] — [arXiv 2010.00590](https://arxiv.org/abs/2010.00590v3). Code and data: [github.com/CSSLab/social-dimensions](https://github.com/CSSLab/social-dimensions) [S]. The partisan axis is a US left-right axis **[US-only axis]**. A secondary source describes the embedding as word2vec with communities as "words" and users as "contexts" [S] — [EMNLP Findings 2024.586](https://aclanthology.org/2024.findings-emnlp.586.pdf). word2vec is normally trained with negative sampling **[NEG?]**; I did not confirm the training objective from the paper itself.
- The Waller & Anderson paper itself states that community embeddings were first proposed by Martin and then refined by Kumar et al. and by Waller & Anderson (2019, "Generalists and specialists", WWW) [S] — [arXiv 2010.00590 PDF](https://arxiv.org/pdf/2010.00590); [WWW 2019 paper](https://www.cs.toronto.edu/~ashton/pubs/actdiv-www2019.pdf)
- **De Francisci Morales, Monti, Starnini, "No echo in the chambers of political interactions on Reddit", Scientific Reports 11:2818, 2021.** Signal: posting in candidate-specific subreddits identifies Trump vs Clinton supporters. Method: reply network compared with a degree-preserving rewiring null model, plus logit regression with confounders. Finding: cross-cutting replies between the two camps are *more* frequent than expected, i.e. no echo chamber; Clinton supporters are especially likely to reply to Trump supporters. Open access, CC BY. [S] **[US-only]** — [PMC7854755](https://pmc.ncbi.nlm.nih.gov/articles/PMC7854755); [arXiv 2102.05477](https://arxiv.org/pdf/2102.05477)
- **Okawa & Iwata, SINN, KDD 2022** labels Reddit posts purely by subreddit: posts in r/conservative = 1, posts in r/libertarian = 0 (1,335 users, 22,563 posts, Apr-Nov 2020). [P] **[US-only]** — [ar5iv 2207.03990](https://ar5iv.labs.arxiv.org/html/2207.03990)
- **Kitchener, Anantharama, Angus, Raschky, "Predicting Political Ideology from Digital Footprints", arXiv 2206.00397, 2022.** About 91,000 username-flair pairs; ideology predicted from Reddit activity; accuracy up to 90.63% on the economic dimension; **adding the text of comments does not improve accuracy**. The authors caution that a flair may not represent the true ideology of the account holder. [S] — [arXiv 2206.00397](https://arxiv.org/pdf/2206.00397)
- **Hofmann, Schütze, Pierrehumbert, "The Reddit Politosphere", ICWSM 2022.** A text and network resource of political subreddits with subreddit metadata: party affiliation (Democratic / Republican), gun-control focus, politician focus, ban status, and **region (Canada, Europe, Middle East, UK, US states, other)**. A later preprint using it reports 120.4M comments, 1.89M users, 498 political subreddits, Jan 2013 - Dec 2017. Public on Zenodo and GitHub. [S] — [ICWSM page](https://ojs.aaai.org/index.php/ICWSM/article/view/19377); [Zenodo 5851729](https://zenodo.org/records/5851729); [GitHub](https://github.com/valentinhofmann/politosphere). Mostly US, but the region tag means UK subreddits can be filtered.

**(b) Flair as self-declared stance**

- **Colacrai, Cinus, De Francisci Morales, Starnini, "Navigating Multidimensional Ideologies with Reddit's Political Compass: Economic Conflict and Social Affinity", arXiv 2401.13656 (submitted to WWW 2024).** Signal: flairs in r/PoliticalCompass and r/PoliticalCompassMemes, mapped to an economic axis (left / center / right) and a social axis (libertarian / center / authoritarian). Data 2020-2022: r/PC about 79K posts and 952K comments, r/PCM about 383K posts and 22.6M comments; after filtering, about 22,500 PC users and 258,000 PCM users with one ideology. Validation: the left-right partisanship inferred with the Waller & Anderson embedding matches the economic flair; **the social-axis flair could not be validated**. Finding: replies are homophilous on the social axis and heterophilous on the economic axis (left-right replies exceed the null model by about 10% in PC and 15% in PCM); cross-group replies are more toxic. Code in an anonymised repository. [P] — [arXiv 2401.13656](https://arxiv.org/html/2401.13656). Not country-specific.
- A 2026 preprint maps 136 political flair strings to Left / Right / Center with keyword sets and reports 99.2% agreement with a manual check; centrist flairs are dropped from left-right analyses. [S] — [arXiv 2608.13674](https://arxiv.org/pdf/2608.13674)

**(c) Reply tree with agreement / disagreement sign**

- **Pougué-Biyong, Semenova, Matton, Han, Kim, Lambiotte, Farmer, "DEBAGREEMENT: A comment-reply dataset for (dis)agreement detection in online debates", NeurIPS Datasets and Benchmarks 2021.** [P] — [paper PDF](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/6f3ef77ac0e3619e98159e9b6febf557-Paper-round2.pdf); download at [scale.com/open-datasets/oxford](https://scale.com/open-datasets/oxford)
  - 42,894 comment-reply pairs labelled agree / neutral / disagree, with user IDs and timestamps, so each subreddit is a signed, temporal, multi-edge user graph.
  - Per subreddit (start date, users, labelled pairs, % agree / neutral / disagree): **r/Brexit** Jun 2016, 722, 15,745, 29/29/42; r/climate Jan 2015, 4,580, 5,773, 32/28/40; r/BlackLivesMatter Jan 2020, 2,516, 1,929, 45/22/33; r/Republican Jan 2020, 8,832, 9,823, 34/25/41; r/democrats Jan 2020, 6,925, 9,624, 42/22/36. r/Brexit is UK politics; r/Republican and r/democrats are **[US-only]**.
  - Only pairs where the parent replies directly to the submission were kept; comments of 10-100 words without hyperlinks. For r/Brexit only users who commented on at least ten posts in a month were kept.
  - Annotation: 529 Scale AI annotators, 3-5 per pair, majority vote; **only 33% of annotations had full agreement**; pairs below 2/3 agreement were dropped.
  - Baselines: BERT, XLNet, RoBERTa, DeBERTa all reach **62-64% accuracy** on three classes (22-24 points above the majority class). Training on other subreddits transfers almost perfectly (r/Brexit: 62.4% trained in-domain, 62.2% trained only on the other four).
  - Using only the reply (child) text gives 60.7% on r/Brexit, using only the parent gives 38.1%: the reply text carries nearly all of the signal.
  - Signed-graph community detection on the labelled r/Brexit graph gives four communities: one pro-Brexit, three pro-Remain.
- **Lorge et al., "STEntConv: Predicting Disagreement with Stance Detection and a Signed Graph Convolutional Network", 2024.** Derives each user's stance toward named entities without labels (sentence-BERT), builds a signed user-entity bipartite graph, trains a signed GCN to predict comment-reply disagreement on DEBAGREEMENT. Claims to need no platform-specific features or user history. [S] — [arXiv 2403.15885](https://arxiv.org/abs/2403.15885)
- A 2024 graph-attention model uses the r/climate subset of DEBAGREEMENT. [S] — [arXiv 2407.07038](https://arxiv.org/html/2407.07038v1)
- **Largeron, Mardale, Rizoiu, "Linking the Dynamics of User Stance to the Structure of Online Discussions", IDA 2021.** Brexit discussions on Reddit; predicts a user's future stance from the current profile. Activity features (activity level, posting success, reactions from users of other stances, type of discussions joined) regularly beat a text baseline; the most informative features are the **stance composition of the discussions the user chooses to join**. [P for abstract] — [arXiv 2101.09852](https://arxiv.org/abs/2101.09852)

**(d) Comment score / votes as community endorsement**

- **Monti, De Francisci Morales, Bonchi (KDD 2020)** do *not* train on scores; they hold scores out as external validation. Two checks: (i) the average score a user gets in a subreddit correlates negatively with the inferred user-subreddit distance in opinion space (posts close to the subreddit norm are better received); (ii) "conflictual" reply pairs, defined as parent and reply having scores of opposite sign with absolute score at least 10, are between users who are further apart (Mann-Whitney p < 1e-6), but **the median distance differs by only 0.06**, which the authors call a small effect. [P] — [arXiv 2006.01673](https://arxiv.org/pdf/2006.01673)
- **Lee, Kim, Menczer, Ahn, Kwak, An, "LLMs Can Infer Political Alignment from Online Conversations", arXiv 2603.11253, 2026.** Uses score to build ground truth: users with a positive mean comment score in r/Conservative are labelled Republican and in r/democrats Democratic; 1,000 sampled per side. Five human annotators judging sampled comments reach mean accuracy 0.85, majority vote 0.92, Fleiss kappa 0.576 against these labels. [P] **[US-only]** — [arXiv 2603.11253](https://arxiv.org/html/2603.11253v2). Data and code: [github.com/ByunghweeLee-IU/llm-political-inference](https://github.com/ByunghweeLee-IU/llm-political-inference)
- **Weld, Glenski, Althoff, "Political Bias and Factualness in News Sharing across more than 100,000 Online Communities"**: on all 559 million Reddit links 2015-2019 (35 million news links), community voting and crossposting reduce the reach of extremely biased and low-factual sources regardless of community leaning. [S] — [arXiv 2102.08537](https://arxiv.org/pdf/2102.08537v2)

**(e) Shared links / news-domain scores**

- Same Weld et al. paper: right-leaning communities have 105% more variance in the political bias of their news sources than left-leaning ones. [S] — [arXiv 2102.08537](https://arxiv.org/pdf/2102.08537v2)
- **Cinelli, De Francisci Morales, Galeazzi, Quattrociocchi, Starnini, "The echo chamber effect on social media", PNAS 118(9), 2021.** Assigns user leaning from the news sources / content they engage with on Gab, Facebook, Reddit and Twitter (over 100 million items, 2010-2018, topics such as gun control, vaccination, abortion). Homophilic clusters dominate Facebook and Twitter; the effect is absent on Reddit; segregation in news consumption is higher on Facebook than on Reddit. Open access. [S] — [PMC7936330](https://pmc.ncbi.nlm.nih.gov/articles/7936330/); [ISI summary](https://www.isi.it/news/2021-02-de-francisci-morales-starnini)
- A 2025 preprint builds an "information-diet" network linking subreddits to 208.3K external domains from Pushshift and labels users by participation across groups. [S] — [arXiv 2510.27467](https://arxiv.org/html/2510.27467v1)
- **"Estimating the ideology of political YouTube videos", Political Analysis, 2023.** Scales YouTube videos from which subreddits link to them, via correspondence analysis over Reddit posts; this is the link-sharing analogue of retweet scaling, with the subreddit as the "user". [S] — [Cambridge PDF](https://resolve.cambridge.org/core/services/aop-cambridge-core/content/view/BE9735E49B2DF8E5F3720B78A47015EC/S1047198723000426a.pdf/estimating-the-ideology-of-political-youtube-videos.pdf)

**(f) The user's own text as the unit (author consistency)**

- **Rocca & Yarkoni, "Language as a fingerprint: Self-supervised learning of user encodings using transformers", EMNLP Findings 2022.** Fine-tunes DistilBERT on Reddit posts with a user-based triplet loss: posts by the same user are positives. No labels. General user encoding, not stance. [S] **[NEG]** (triplet loss) — [ACL Anthology](https://preview.aclanthology.org/dashboard/2022.findings-emnlp.123)
- **Andrews & Bishop, "Learning Invariant Representations of Social Media Users", EMNLP 2019 (D19-1178).** Author embeddings from "episodes" of posts drawn from different time periods, using text + subreddit + timestamp, trained so that the representation is stable over time. [S] **[NEG?]** (metric-learning objective, not confirmed) — [ACL Anthology D19-1178](https://preview.aclanthology.org/author-url/D19-1178.pdf)
- An account-embedding study over more than 300 million comments from about 1 million accounts aggregates posts per author because single comments of one account do not cluster well. [S] — [arXiv 2105.07263](https://arxiv.org/pdf/2105.07263v1.pdf)
- In DEBAGREEMENT, and in Kitchener et al., text is the *weaker* signal: comment text adds nothing over participation features for flair prediction [S] — [arXiv 2206.00397](https://arxiv.org/pdf/2206.00397); and activity features beat text for future Brexit stance [P abstract] — [arXiv 2101.09852](https://arxiv.org/abs/2101.09852)

### Inferences
- The retweet is replaced on Reddit mostly by "which room you stand in" (subreddit) rather than "what you pass on". That signal is strong between subreddits and **empty inside one subreddit**. For r/ukpolitics and r/unitedkingdom taken alone, subreddit membership gives nothing unless each user's activity in *other* subreddits is pulled in (the Waller & Anderson / Kitchener route).
- The closest structural analogue to our split-half retweet objective is split-half **authorship**: predict the prototype assignment of half of a user's comments from the other half. Existing same-author work (Rocca & Yarkoni; Andrews & Bishop) shows the signal exists on Reddit but trains with triplet / metric losses; a prototype-prediction version without negatives would be new as far as I found. The known risk, visible in those papers, is that same-author objectives learn *style and topic* at least as much as stance.
- A second analogue is a **signed reply edge**: an "agree" reply is an endorsement, a "disagree" reply is an anti-endorsement. DEBAGREEMENT gives 15,745 labelled r/Brexit pairs and a classifier that transfers across subreddits, but at 62-64% three-class accuracy the edges are noisy, and human annotators only fully agreed on a third of pairs. An LLM could label reply pairs instead; I found no paper reporting LLM accuracy on DEBAGREEMENT.
- Score is a weak, community-relative signal. It says "this subreddit liked it", not "this user endorsed it", and the one quantitative check (Monti et al.) found a real but small effect. It is safer as a validation target than as a training target.
- Unmoderated reply contact is not endorsement on Reddit: both the 2016 election study and the Political Compass study find *more* cross-camp replies than chance. Treating a raw reply edge as positive would be wrong.

### Gaps
- **Kumar, Hamilton, Leskovec, Jurafsky, "Community interaction and conflict on the web" (WWW 2018)**: I recall this as the source of widely used Reddit user/subreddit embeddings and of the cross-subreddit hyperlink "conflict" dataset, but the search did not return it and I did not verify title, method, or data link in this session.
- **Rajadesingan et al., "Political discussion is abundant in non-political subreddits"**: not returned by search; unverified.
- Flair on r/ukpolitics, r/unitedkingdom or r/CanadaPolitics as a stance label: I found no paper using these. Whether r/ukpolitics flair is informative (it is free-text) is unknown.
- Awards, quoting, and crossposting as *user-level* endorsement: no paper found. Crossposting only appears as a community-level moderating effect in Weld et al.
- A search snippet reported that "political inference on Reddit is challenging, with our best model only attaining 0.60 AUC across all users", and another that a study scored users from 77,871 partisan URLs using the Robertson et al. 2018 domain list. I could not tell which paper each sentence came from (candidates: [arXiv 2311.15294](https://arxiv.org/pdf/2311.15294), [ACL Findings 2022.43](https://aclweb.org/anthology/2022.findings-acl.43.pdf)); do not cite without checking.
- Waller & Anderson's exact training objective (negative sampling or not), the seed pairs for the partisan axis, and their validation numbers were not read from the full text.

---

## 2. Opinion dynamics models fitted to Reddit, and whether individuals change

### Takeaway
Every study I found that looks at the same Reddit users over time reports that **individuals rarely move**: aggregate shifts come from who arrives and who leaves, not from persuasion. The most relevant single paper for our UK corpora is a 2026 r/Brexit study that explicitly attributes apparent stance dynamics to selection bias in user retention.

### Cited Findings

- **Monti, De Francisci Morales, Bonchi, "Learning Opinion Dynamics From Social Traces", KDD 2020.** [P] **[US-only]** — [arXiv 2006.01673](https://arxiv.org/pdf/2006.01673); code [github.com/corradomonti/learnable-opinion-dynamics](https://github.com/corradomonti/learnable-opinion-dynamics)
  - Model: the Jager & Amblard bounded-confidence model with backfire, rewritten as a probabilistic generative model. Two macro parameters, a latitude of acceptance and a latitude of contrast (0 <= eps+ < eps- <= 2): interactions between users closer than eps+ are positive and pull them together, further than eps- are negative and push them apart. Opinions and interaction signs are latent; inference by online EM.
  - Observed signals: (i) user-user replies (interactions, sign unknown), (ii) user posts in a subreddit (actions; a user is more likely to post in a subreddit near their opinion). Opinion axis is anchored by fixing r/democrats = -1 and r/Republican = +1, or r/The_Donald = +1.
  - Data: Reddit 2008-2017, monthly buckets; r/politics plus the 50 subreddits most similar to it by user base; **375 users** who posted at least 10 comments a month on r/politics in at least half the months; about 144k user-subreddit arcs and 90k user-user arcs.
  - Result: the best-fitting scenario is high acceptance; average precision on real user-subreddit links 0.934; "the backfire effect is negligible" among these users.
- **Okawa & Iwata, "Predicting Opinion Dynamics via Sociologically-Informed Neural Networks" (SINN), KDD 2022.** [P] — [ar5iv 2207.03990](https://ar5iv.labs.arxiv.org/html/2207.03990); code and sample data [github.com/mayaokawa/opinion_dynamics](https://github.com/mayaokawa/opinion_dynamics)
  - Method: opinion-dynamics models (DeGroot, bounded confidence, etc.) written as ODEs; a neural network approximates each user's opinion trajectory and is penalised by the ODE residual (physics-informed style); Gumbel-Softmax for stochastic interactions.
  - Real datasets: Twitter BLM (1,721 users, 16,858 posts, 4 manual classes), Twitter Abortion (2,359 users, 24,217 posts, 4 manual classes), **Reddit Politics** (1,335 users, 22,563 posts, 2 classes from subreddit identity r/libertarian vs r/conservative, 30 Apr - 3 Nov 2020). **[US-only]** for all three.
  - Reddit result (F1 / accuracy): SINN 0.884 / 0.927; NN without ODE loss 0.824 / 0.875; Voter 0.500 / 0.628; SLANT 0.496 / 0.733; DeGroot 0.389 / 0.807.
  - Caveat that follows from the labelling: the Reddit "opinion" of a post is just the subreddit it was posted in, so the task is predicting which of two subreddits a user posts in next.
- **Rizoiu, Khuu, Law, Largeron, "Brexit Means Brexit: Selection Bias, Echo Chambers, and Entrenched Opinion on Reddit", arXiv 2603.07509, March 2026 (no venue stated).** [P] UK politics, not US. — [arXiv 2603.07509](https://arxiv.org/html/2603.07509v1)
  - Data: r/Brexit, Nov 2015 - Feb 2021, 871,955 items (56,017 posts, 815,938 comments), split into 27 event-based periods.
  - Labels: 5,895 items annotated on Mechanical Turk, eight workers each, majority label, items with fewer than five of eight agreeing dropped; 295 pro-Brexit (5.0%), 1,079 anti (18.3%), 4,521 neither (76.7%); agreement 0.804 after filtering (0.740 before).
  - Stance model: BERT with continued pre-training on the subreddit, then fine-tuned; macro-F1 0.555, accuracy 0.783 in five-fold CV, versus 0.320 for a Twitter-trained baseline.
  - User stance: per period, a **continuous polarity in [-1, +1]** computed from the user's counts of pro, neutral and anti comments (-1 strongly anti-Brexit, +1 strongly pro).
  - Findings: **70.5% of users appear in only one period; fewer than 1% stay active across three consecutive periods**. Current polarity is the strongest predictor of future polarity. Opinion change among persistent users is minimal; the authors' wording is that persuadable users have left. Adding stance triads, a graph attention network or a BiLSTM moved test F1 only from 0.368 to 0.371. Nearly 40% of user-level interactions are between like-minded users.
  - Availability: dataset "will be made available upon publication"; no code mentioned.
- **Waller & Anderson, Nature 2021**: individual-level polarization is rare; the 2016 shift was driven by new and newly political users. [P abstract] — [arXiv 2010.00590](https://arxiv.org/abs/2010.00590v3)
- **Phadke, Samory, Mitra, "Pathways through Conspiracy: The Evolution of Conspiracy Radicalization through Engagement in Online Conspiracy Discussions", ICWSM 2022.** 36K users who first commented in r/conspiracy, followed through 169M contributions. Four engagement pathways: steady high, increasing, decreasing, steady low; users on steady-high and increasing pathways pass through successive radicalization stages. Stance is not measured; engagement volume in conspiracy communities is the proxy. [S] — [ICWSM](https://ojs.aaai.org/index.php/ICWSM/article/view/19333); [arXiv 2204.10729](https://arxiv.org/pdf/2204.10729v1.pdf)
- **Horta Ribeiro et al., "The Evolution of the Manosphere Across the Web", ICWSM 2021.** 28.8M posts from 6 forums and 51 subreddits. Older communities (Pick Up Artists, Men's Rights Activists) lose active users to newer ones (Incels, MGTOW); the newer ones are more toxic and misogynistic. "Change" is measured as **migration of the same account between communities**, not as stance of text. [S] — [arXiv 2001.07600](https://arxiv.org/abs/2001.07600v5)
- **Horta Ribeiro, Jhaver, Zannettou, Blackburn, Stringhini, De Cristofaro, West, "Do Platform Migrations Compromise Content Moderation? Evidence from r/The_Donald and r/Incels", PACM HCI (CSCW2) 2021.** After the communities moved off Reddit, posts, active users and newcomers fell; r/The_Donald users who followed showed increases in toxicity- and radicalization-related signals. [S] **[US-only]** for r/The_Donald — [arXiv 2010.10397](https://arxiv.org/abs/2010.10397v3)
- **r/changemyview in the LLM era.** A University of Zurich team ran semi-automated LLM accounts in r/ChangeMyView from Nov 2024 to Mar 2025, commenting on 1,061 posts and receiving 137 deltas; press reports give persuasion rates three to six times the roughly 3% human baseline, with a personalised variant best. The study was undisclosed, drew a formal complaint, and the authors said they would not publish. A 2026 preprint analyses a publicly released dataset from this discontinued experiment. [S, secondary sources for the numbers] — [extended abstract hosted by Retraction Watch](https://retractionwatch.com/wp-content/uploads/2025/04/ExtendedAbstract-Zurich-AI-Reddit.pdf); [The Decoder](https://the-decoder.com/researchers-used-ai-to-manipulate-reddit-users-scrapped-study-after-backlash/); [arXiv 2606.05256](https://arxiv.org/pdf/2606.05256). Reports conflict on whether the ethics committee required withholding publication.
- A delta in r/changemyview is a self-reported, platform-specific signal and does not establish a lasting change of view. [S, commentary] — [Dataconomy](https://dataconomy.com/2025/04/29/the-reddit-experiment-that-exposed-ai-quiet-power-to-persuade)

### Inferences
- Three independent designs (Reddit-wide community embeddings; r/Brexit comment-level stance; r/politics generative model) agree: within-user change is small, and what looks like opinion dynamics at the population level is turnover. Any Reddit forecasting model has to separate composition change from within-user change, which is the same question our ruwar single-user test asks.
- Retention is the binding constraint on Reddit. With 70% of r/Brexit users present in one period only, a per-user dynamics model has very few usable trajectories; r/ukpolitics is a standing community and may retain better, but this needs measuring before anything else.
- The two opinion-dynamics models actually *fitted* to Reddit use tiny, heavily filtered user sets (375 and 1,335 users) and define opinion through subreddit identity. Neither measures stance from text.
- On Reddit "opinion change" has been operationalised four ways: (1) change in which subreddits a user posts in, (2) change in a per-period polarity from classified comments, (3) change in engagement volume with a fringe community, (4) an explicit delta. Only (2) is comparable to our LLM stance axis.

### Gaps
- **Tan, Niculae, Danescu-Niculescu-Mizil, Lee, "Winning Arguments" (WWW 2016)**: the standard r/changemyview reference; not retrieved or verified in this session.
- No 2023-2024 peer-reviewed r/changemyview LLM study was found by my search; only the Zurich experiment and its re-analysis.
- I found no opinion-dynamics model fitted to a UK or non-US Reddit corpus other than the Rizoiu et al. regressions.
- Whether the r/Brexit dataset of Rizoiu et al. has been released yet is unknown.

---

## 3. Stance without manual labels: weak supervision and LLM labelling

### Takeaway
The current methodological consensus is: LLM zero-shot stance is good enough to use but must be validated on a few hundred hand-labelled items per target; for a **continuous** score, asking the model for a number produces heaping at arbitrary values, and pairwise comparison or probability-weighted scoring measures better. The most common continuous scale in political science is 0-100 with labelled endpoints, validated by correlation with expert or crowd ratings.

### Cited Findings

**Non-LLM weak supervision (older standard references)**

- **Barberá, "Birds of the Same Feather Tweet Together: Bayesian Ideal Point Estimation Using Twitter Data", Political Analysis 2015.** Ideology as a latent variable inferred from which political actors a user follows (Bayesian spatial following model); applied to the US and five European countries. The `tweetscores` R package is unmaintained and only supports Twitter API v1.1. A 2024 BJPolS study applies follower-based ideal points to British MPs. [S] — [Cambridge](https://www.cambridge.org/core/journals/political-analysis/article/birds-of-the-same-feather-tweet-together-bayesian-ideal-point-estimation-using-twitter-data/91E37205F69AEA32EF27F12563DC2A0A); [GitHub](https://github.com/pablobarbera/twitter_ideology); [British MPs](https://resolve.cambridge.org/core/services/aop-cambridge-core/content/view/1627B42FE1A547458DB1ED860CE502F1/S0007123424000450a.pdf/estimating-ideal-points-of-british-mps-through-their-social-media-followership.pdf)
- **Hashtag weak labels then distant supervision**: a 2023 paper weak-labels millions of tweets with stance hashtags and trains a BERT stance detector for COVID-19 and US Election 2020 targets [S] **[US-only]** — [arXiv 2303.12029](https://arxiv.org/pdf/2303.12029). Kumar et al. 2021 extend hashtag weak labels to Twitter replies [S] — [arXiv 2103.07098](https://arxiv.org/abs/2103.07098)
- **Stefanov, Darwish, Atanasov, Nakov, "Predicting the Topical Stance and Political Leaning of Media using Tweets", ACL 2020**: unsupervised user stance from retweet behaviour, then used as labels for media outlets; 82.6% accuracy against Media Bias/Fact Check. [S] — [arXiv 1907.01260](https://arxiv.org/pdf/1907.01260)
- **Jiang, Ren, Ferrara, Retweet-BERT, 2022**: profile text plus retweet network, no human annotation. [S] **[US-only]**, **[NEG?]** — [arXiv 2207.08349](https://arxiv.org/pdf/2207.08349v4)
- Seed-and-propagate: politicians and hashtags as seeds, label spreading through the retweet network, about 1 million users; two seed sets agree on 93.4% of shared users. [S] — [arXiv 2308.01453](https://arxiv.org/pdf/2308.01453)
- **Melton & Reid 2024**: a user-hashtag heuristic plus a semi-supervised GNN over the user interaction graph **outperforms zero-shot GPT-4 stance labelling**. [S] — [arXiv 2404.10228](https://www.arxiv.org/pdf/2404.10228v1)
- **Pougué-Biyong et al., "Learning Stance Embeddings from Signed Social Graphs" (SEM), 2023**: signed topic graph of Twitter users, joint user and topic embeddings, cold-start stance on unseen topics. Twitter only. [S] **[NEG?]** — [arXiv 2201.11675](https://web3.arxiv.org/pdf/2201.11675v2)

**LLM stance classification: accuracy, prompts, failure modes**

- **Burnham, "Stance Detection: A Practical Guide to Classifying Political Beliefs in Text", arXiv 2305.01723 (2023; published by Cambridge University Press, Sept 2024).** [P] — [arXiv 2305.01723](https://arxiv.org/html/2305.01723v2)
  - Definition: stance is how the author would answer a proposition; it is textual entailment, and it is distinct from sentiment.
  - Three routes: supervised (needs roughly 1,000-2,000 balanced labels), NLI zero-shot (default starting point, reproducible), in-context generative LLM (use when context outside the document is needed).
  - Numbers on a Trump-approval tweet test set (MCC): PoliBERTweet supervised 0.68; DeBERTaV3-large NLI 0.65 (base 0.40, small 0.15); **GPT-4 zero-shot 0.78** (accuracy 89%), 0.80 with logit bias; GPT-3.5 0.58; Zephyr-7B 0.59.
  - Validation advice: MCC as the main metric; **about 300 hand labels gives a 5% margin of error at 95% confidence**; test synonymous hypotheses / prompts for sensitivity (nine paraphrases gave MCC 0.62-0.66); use a second independent model as a check.
  - Prompt advice: task and persona in the system message, fixed label set, no explanation, temperature 0, logit bias on label tokens; few-shot is unstable; chain-of-thought gave no gain for GPT-4 and tripled cost.
  - Failure modes: missing context when the target is not named (34% of documents not mentioning Trump were ambiguous versus 19.5% of those that did); hypothesis wording; NLI disagreed slightly more for conservative authors.
- **Cruickshank & Ng, "Prompting and Fine-Tuning Open-Sourced Large Language Models for Stance Classification", arXiv 2309.13734 (2023, revised 2024).** 10 open models, 7 prompting schemes. LLMs can match in-domain supervised models but performance is inconsistent across datasets and prompts; fine-tuning did not reliably beat zero-shot. Code: github.com/ijcruic/LLM-Stance-Labeling. Preprint. [S] — [arXiv 2309.13734](https://arxiv.org/abs/2309.13734)
- **Gül, Lebret, Aberer, "Stance Detection on Social Media with Fine-Tuned Large Language Models", arXiv 2404.12171, 2024.** Fine-tunes gpt-3.5-turbo-1106, Llama-2 and Mistral-7B on public stance datasets; all fine-tuned models beat prior benchmarks; the small open models are competitive. [S] — [arXiv 2404.12171](https://arxiv.org/html/2404.12171v1)
- **Ziems, Held, Shaikh, Chen, Zhang, Yang, "Can Large Language Models Transform Computational Social Science?", Computational Linguistics 2024.** 13 models, 25 English CSS benchmarks, zero-shot. On classification tasks LLMs do not beat the best fine-tuned models but reach fair agreement with humans. [S] — [arXiv 2305.03514](https://arxiv.org/html/2305.03514v3)
- **Lee et al. 2026 (LLMs infer political alignment)**: zero-shot GPT-4o macro-F1 at the single-text level is only 0.647 (Debate.org) and 0.624 (Reddit), Llama-3.1-8B 0.619 and 0.534; the best supervised baselines 0.612 and 0.579. **Aggregating per user with the model's own 1-5 confidence lifts Reddit general-topic performance from 0.606 to 0.799.** Accuracy falls with topical distance from politics. [P] **[US-only]** — [arXiv 2603.11253](https://arxiv.org/html/2603.11253v2)
- **Stereotype bias**: "Are Stereotypes Leading LLMs' Zero-Shot Stance Detection?" (EMNLP 2025) finds LLM stance labels shift with dialect and text complexity, e.g. associating African American dialect with opposition to Trump. [S] — [arXiv 2510.20154](https://arxiv.org/pdf/2510.20154)
- **Over-attribution of stance**: a 2024 FlanT5 case study finds a positivity bias, overconfidence in assigning a stance when none exists, and questionable gold labels; prompt wording, decoding strategy and negation all move results. [S] — [arXiv 2403.00236](https://arxiv.org/abs/2403.00236)
- A 2026 EMNLP Findings paper reports that on low-complexity texts models over-attribute stance with a bias toward AGAINST, and accuracy drops sharply at intermediate complexity. [S] — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1836.pdf)
- A 2026 preprint on target-stance extraction in political discussion reports F1 0.76 for target identification and 0.87 for stance for the best model. [S] — [arXiv 2603.23531](https://arxiv.org/html/2603.23531v1)

**LLM continuous scaling: scales and validation**

- **Le Mens & Gallego, "Positioning Political Texts with Large Language Models by Asking and Averaging", Political Analysis 2025.** [P] — [arXiv 2311.16639](https://arxiv.org/html/2311.16639v3)
  - Scale: **0-100**, 0 = "Extremely left", 100 = "Extremely right"; "NA" for non-political text. Manifesto sentences get two 0-100 scales (economic, social). A policy-specific variant: 0-100 anti-subsidy to pro-subsidy with background on the debate in the prompt.
  - Prompt: "Where does this text stand on the 'left' to 'right' wing scale?", JSON output with key Score, temperature 0, 20-token cap.
  - Unit: score each tweet or sentence, then **average** to position the actor or document. Scoring a whole manifesto in one prompt is worse than sentence-by-sentence averaging.
  - Validation: against crowd ratings of 899 tweets, DW-NOMINATE for senators of the 117th Congress (overall and within party), expert and crowd coding of British manifestos, and EU speeches in translation (10 languages); correlations above .90 for the best models (GPT-4o, GPT-4 Turbo, Mixtral 8x22B, Llama 3 70B, Aya 23). An LLM score is worth roughly 5-7 human raters on tweets.
  - Cautions: cross-language differences can bias downstream analysis; results are bounded by what is in the text; validate per application.
- **O'Hagan & Schein, "Measurement in the Age of LLMs: An Application to Ideological Scaling", arXiv 2312.09203 (2023-24).** Elicits numeric ideology scores directly from the LLM for legislators and texts; scales agree closely with established ones; the authors themselves note the approach should not "work" by classical measurement standards. [S] **[US-only]** — [arXiv 2312.09203](https://arxiv.org/abs/2312.09203v2)
- **Wu, Nagler, Tucker, Messing, "Large Language Models Can Be Used to Estimate the Latent Positions of Politicians", arXiv 2303.12057, 2023.** ChatGPT-3.5 compares pairs of senators of the 116th Congress (given name, party, state) on liberal-conservative, gun control and abortion; a Bradley-Terry model turns the comparisons into "LaMP" scores. Validated against existing ideology measures, interest-group ratings and votes. [S] **[US-only]** — [arXiv 2303.12057](https://arxiv.org/abs/2303.12057v4)
- **Wu et al., "Concept-Guided Chain-of-Thought Prompting for Pairwise Comparison Scaling of Texts with LLMs", 2023.** Pairwise comparison of *tweets* plus Bradley-Terry; correlates with human judgments better than Wordfish. [S] — [arXiv 2310.12049](https://arxiv.org/abs/2310.12049v1)
- **Licht, Sarkar, Wu, Goel, Stoehr, Ash, Hoyle, "Measuring Scalar Constructs in Social Science with LLMs", EMNLP 2025.** Compares four approaches on political-science datasets. **Direct pointwise scores bunch (heap) at arbitrary numbers**; pairwise comparison measures better than direct scoring; the **token-probability-weighted mean of pointwise scores beats both**; fine-tuning a small model on as few as 1,000 training pairs matches or exceeds prompting. [P abstract] — [arXiv 2509.03116](https://arxiv.org/abs/2509.03116)
- **DiGiuseppe 2025**, LLM paired comparisons to scale open-ended survey answers into continuous latent scales. [S] — [notes page](https://fabiogiglietto.github.io/fg-zettelkasten/Papers/DiGiuseppe2025-es)
- A 2025 preprint argues LLM pairwise comparison scales poorly and estimates LLM error rates from the preferences themselves. [S] — [arXiv 2510.22219](https://fugumt.com/fugumt/paper_check/2510.22219v1_enmode)

### Inferences
- Our evaluation setup (LLM scores each post on [-1, 1]) is the same design as Le Mens & Gallego's 0-100 scale and Rizoiu et al.'s per-user polarity; a linear rescale makes them identical. The parts of their protocol we should match are: an explicit "not about this issue" option instead of forcing 0, per-item scoring followed by averaging, and a human-rated validation subset.
- Two things in the literature bear directly on how trustworthy a per-post [-1, 1] number is. (1) Heaping: pointwise LLM scores cluster on a few values, so a histogram of LLM stance is partly an artefact of the model's preferred numbers. Probability-weighted scoring removes most of it at no extra labelling cost. (2) Over-attribution: models assign a stance to texts that have none, and in the one hand-labelled Reddit stance corpus found here about three quarters of items are "neither". Without an abstain option the centre of our histogram will be polluted.
- Single-post LLM labels are weak (macro-F1 about 0.6 for partisanship) while user-level aggregates are strong (about 0.8). Claims about distributions over users are on firmer ground than claims about individual posts.
- Minimum credible validation, by the standards above: about 300 hand-labelled posts per target, report MCC or correlation, and re-run with paraphrased prompts.

### Gaps
- Per-task stance numbers from Ziems et al. were not retrieved.
- I found no paper validating an LLM continuous stance score specifically on Reddit comments against human raters; Rizoiu et al. use a fine-tuned BERT and no LLM.
- Darwish et al.'s unsupervised user stance detection (retweet features, UMAP, clustering; ICWSM 2020) is the standard reference for retweet-based unsupervised stance, but my search did not return it and I did not verify it here.
- Media-bias domain lists (Robertson et al. 2018; Media Bias/Fact Check; AllSides) are US-centric; I did not find a validated UK news-domain ideology list.
- Publication status of O'Hagan & Schein beyond the arXiv preprint and workshop versions is unknown.

---

## 4. Work applying one belief-embedding method to both Twitter and Reddit

### Takeaway
I found no paper that trains the same belief or stance embedding on both Twitter and Reddit and reports what changes. The nearest items are a cross-platform echo-chamber comparison (different signal per platform) and belief embeddings trained on Debate.org, where an explicit vote plays the role of the retweet.

### Cited Findings
- **Cinelli et al., PNAS 2021** apply one measurement framework (user leaning from consumed/produced content, homophily in the interaction network) to Twitter, Facebook, Reddit and Gab, and find homophilic clustering on Twitter and Facebook but not on Reddit. [S] — [PMC7936330](https://pmc.ncbi.nlm.nih.gov/articles/7936330/)
- **Lee, Aiyappa, Ahn, Kwak, An, "A semantic embedding space based on large language models for modelling human beliefs", Nature Human Behaviour 9(9):1928-1940, 2025.** Fine-tunes an S-BERT (RoBERTa-based, 768-d) on Debate.org users' debate participation and **voting records**, so that distance between belief statements reflects co-holding by the same people; used to infer a user's stance on new topics from existing beliefs and to study "relative dissonance". Data and models: github.com/ByunghweeLee-IU/Belief-Embedding. [S] **[NEG?]** (S-BERT fine-tuning is usually contrastive/triplet; not confirmed here). Debate.org is US-heavy. — [arXiv 2408.07237](https://arxiv.org/abs/2408.07237v3); [journal record](https://ideas.repec.org/a/nat/nathum/v9y2025i9d10.1038_s41562-025-02228-z.html)
- The same group's 2026 paper uses Debate.org (self-reported party) and Reddit (score-filtered subreddit membership) side by side for LLM inference; text-level performance is lower on Reddit than on Debate.org for both models (GPT-4o 0.624 vs 0.647; Llama 0.534 vs 0.619). [P] — [arXiv 2603.11253](https://arxiv.org/html/2603.11253v2)
- Transfer of text stance models from Twitter to Reddit is poor: on r/Brexit a Twitter-trained stance baseline reaches macro-F1 0.320 versus 0.555 for a model adapted to the subreddit. [P] — [arXiv 2603.07509](https://arxiv.org/html/2603.07509v1)
- STEntConv is claimed by its authors to be platform-agnostic but is evaluated on Reddit only. [S] — [arXiv 2403.15885](https://arxiv.org/abs/2403.15885)

### Inferences
- What changes between platforms, pieced together from the above: on Twitter the endorsement graph is homophilous and retweets are near-pure endorsement; on Reddit the interaction graph is *not* homophilous, single comments are less informative about the author, and the reliable signal moves up a level to the community. A method that keeps the same objective across platforms therefore needs a different "positive pair" definition on Reddit, and a cross-platform comparison of that kind appears to be an open slot.
- Debate.org shows the retweet-style objective works whenever there is an explicit, user-attributed endorsement act (a vote). Reddit withholds exactly that (voter identity is private).

### Gaps
- No confirmed same-method Twitter + Reddit belief-embedding paper. This is an absence in my search, not proof that none exists.
- The exact training loss of the Nature Human Behaviour belief embedding was not read.

---

## 5. Other platforms without (or with different) repost signals

### Takeaway
Where a repost-like act exists (Bluesky reposts, Telegram forwards, Mastodon boosts) researchers reuse the Twitter playbook and treat it as endorsement; where it does not, they fall back on reply networks plus a text or LLM classifier. Evidence outside Bluesky and Telegram is thin in what I found.

### Cited Findings
- **Bluesky.** Quelle & Bovet, "Bluesky: Network topology, polarization, and algorithmic curation" (PLOS ONE 2025) analyse the complete network of follows, replies, likes and reposts; the platform is almost homogeneously left-of-center, with ideological variation mainly on Israel-Palestine. [S] — [arXiv 2405.17571](https://arxiv.org/html/2405.17571v2). "Politics and polarization on Bluesky" (2025) builds **repost networks per political topic** to derive user stance. [S] — [arXiv 2506.03443](https://arxiv.org/html/2506.03443v1). Likes are public on Bluesky, unlike Reddit votes.
- **Mastodon and Bluesky replies.** "Who Talks to Whom: Quantifying Echo Chamber Effects in Emerging Social Media Platforms" (ICWSM) uses replies rather than boosts, on the argument that replies are the clearest expression of opinion; finds weaker echo chambers than on Twitter, with frequent cross-ideological exchange on Mastodon. The authors note reposts usually signal endorsement but not always engagement. [S] — [ICWSM](https://ojs.aaai.org/index.php/ICWSM/article/view/42705)
- **Telegram forwards.** Alvisi, Tardelli, Tesconi, "Mapping the Italian Telegram Ecosystem" (2025): directed weighted forwarding network over 13,151 Italian chats (final graph 11,305 nodes, 227,642 edges), Louvain gives 15 communities with strong thematic and ideological homophily; **an LLM classifies each chat's political orientation**. [S] — [arXiv 2504.19594](https://arxiv.org/abs/2504.19594). A 2024 paper maps Italian and English conspiracy spheres through message forwarding and linked chats. [S] — [arXiv 2404.18602](https://arxiv.org/html/2404.18602v1). A 2022 study maps the UK far-right Telegram network with random-walk community detection. [S] — [Applied Network Science](https://link.springer.com/article/10.1007/s41109-022-00513-8). TeleScope dataset provides channel-to-channel forwarding graphs. [S] — [arXiv 2504.19536](https://arxiv.org/pdf/2504.19536)
- **YouTube.** Video ideology has been estimated from Reddit: which subreddits link to which videos, scaled by correspondence analysis. [S] — [Political Analysis 2023](https://resolve.cambridge.org/core/services/aop-cambridge-core/content/view/BE9735E49B2DF8E5F3720B78A47015EC/S1047198723000426a.pdf/estimating-the-ideology-of-political-youtube-videos.pdf)

### Inferences
- Telegram forwards are a channel-level, attributed repost and are used exactly as retweets are; our method should transfer there with channels in the role of users.
- The pattern "structure gives communities, an LLM names their orientation" (Italian Telegram paper) is the emerging default on platforms with no seed politicians to anchor an axis.

### Gaps
- No usable sources found for Weibo reposts, VK, or YouTube comment-based user stance; my one search on these returned only Twitter papers.
- None of the Telegram results explicitly tests whether a forward is an endorsement; that reading is the papers' working assumption.
- The Bluesky and Mastodon findings above are from search summaries only.
