# Public social media datasets for stance/belief representation and opinion-dynamics forecasting (non-US focus, as of Nov 2026)

Verification legend used throughout:
- **[V]** = I opened the hosting page (Zenodo / GitHub / Hugging Face / arXiv abstract) in this session and the stated facts come from it.
- **[S]** = taken from a search-result summary of the paper or page; the page itself was not opened or did not render. Treat as "claimed".
- **[F]** = the fetch failed (empty page or 404); existence is known only indirectly.

Requirement shorthand: (a) many users x many endorsements, (b) timestamps, (c) months on one topic, (d) text + some stance labels.

---

## 1. Which datasets were released by the opinion-dynamics and belief-embedding papers themselves?

### Takeaway
The method papers release very little usable non-US data: InfoVGAE ships only reduced Eurovision/US-election/Congress-bill files, SINN ships a 100-user text-free abortion sample plus synthetic data, and the large Russia-Ukraine Twitter releases (Chen & Ferrara, Shevtsov et al.) are tweet-ID-only, which is effectively dead given the X API. The usable topic corpora come from separate dataset papers (Telegram war channels, Brexit Reddit/Twitter, Brazil 2022, Chile plebiscites), and most Twitter ones are again ID-only.

### Cited Findings

**Method-paper releases**
- InfoVGAE (Li et al., SIGIR 2022). Repo README says pre-processed datasets are in `dataset/election`, `dataset/eurovision`, `dataset/bill`, and that these are "smaller versions" because of GitHub file-size limits; whole clone is about 297 MB; no external download link for the full data; fields (text / timestamps) not documented on the README [V]. Only Eurovision 2016 is non-US. No Russia-Ukraine, Philippines/EDCA or Venezuela data is in the repo — [jinningli/InfoVGAE](https://github.com/jinningli/InfoVGAE)
- InfoVGAE paper itself uses two Twitter datasets (US election, Eurovision 2016) and one Voteview Congress dataset [S] — [arXiv 2110.00210](https://arxiv.org/abs/2110.00210)
- SINN (Okawa & Iwata, KDD 2022). Repo contains only `posts_final_sample_twitter_Abortion.tsv` (100 most active users; rows are user_id, manually annotated opinion label, time; tweet text removed) and three synthetic SBCM files (consensus / clustering / polarization). No Reddit data; `collect_reddit.py` and Twitter scripts need API tokens [V] — [mayaokawa/opinion_dynamics](https://github.com/mayaokawa/opinion_dynamics)
- SINN paper datasets: Twitter #BlackLivesMatter (1 Aug 2020 - 31 Mar 2021), Twitter #Abortion (1 Jun 2018 - 30 Apr 2021), and two political subreddits; all US topics [S] — [arXiv 2207.03990](https://arxiv.org/pdf/2207.03990)
- Monti, De Francisci Morales, Bonchi, "Learning Opinion Dynamics From Social Traces" (KDD 2020): code and reproduction resources at the GitHub repo; whether the Reddit data is bundled was not confirmed [S] — [corradomonti/learnable-opinion-dynamics](https://github.com/corradomonti/learnable-opinion-dynamics); [arXiv 2006.01673](https://arxiv.org/pdf/2006.01673)

**Russia-Ukraine war (Twitter, VK)**
- Chen & Ferrara, "Tweets in Time of Conflict" (ICWSM 2023 dataset paper, arXiv 2203.07488). Tweet IDs only; 620,510,853 tweets in the v1.5 summary; folders 2022-02 to 2023-02 (historical search back to 17 Feb 2022); about 71% English; CC BY-NC-SA 4.0; hydration needs Twitter API tokens [V] — [echen102/ukraine-russia](https://github.com/echen102/ukraine-russia)
- Shevtsov et al., "Twitter Dataset on the Russo-Ukrainian War" (arXiv 2204.08530). 57.3M tweets from 7.7M users in the 2022 paper; a later paper by the same group reports 107.7M tweets from 9.8M users; data on Zenodo, tweet IDs only, with user IDs / tweet IDs / mentions anonymised [S] — [alexdrk14/russoukrainianwar_dataset](https://github.com/alexdrk14/russoukrainianwar_dataset); [arXiv 2204.08530](https://arxiv.org/pdf/2204.08530)
- "Ukraine Conflict Twitter Dataset" (Kaggle, user bwandowando). The Kaggle page title now reads "(Sunset) Ukraine Conflict Twitter Dataset"; page body did not render so size/columns are unverified [F]. A third-party paper describes it as tweets published Feb 2022 - June 2023 [S] — [Kaggle](https://www.kaggle.com/datasets/bwandowando/ukraine-russian-crisis-twitter-dataset-1-2-m-rows)
- VoynaSlov (Park et al., arXiv 2205.12382). Russian-language Twitter + VK (not Telegram); 21M+ activities in v1, >38M posts later; VK released as post/comment IDs only, restorable via the VK Open API; an aggregator lists CC BY-NC-SA 4.0 [S] — [chan0park/VoynaSlov](https://github.com/chan0park/VoynaSlov); [arXiv 2205.12382](https://arxiv.org/pdf/2205.12382v2.pdf)

**Russia-Ukraine war (Telegram, full text)**
- "Russian and Ukrainian War-related Telegram Channels" (University of Helsinki, Zenodo v1, 25 Aug 2025). Open, CC BY 4.0, 49.0 GB. 79,572,856 posts from 4,687 channels; `channels.csv` lists 66,260 channels; `post_fwd.csv` has 18,190,690 forwarded posts (id, peer_id, fwd_from_channel_id, fwd_from_channel_post); post files have id, peer_id, date, message (full text), views, forwards, edit_date. Span 2015-09-22 to 2024-03-26, most channels to 2024-02-01. `leiden_clusters.csv` gives 3,074 channels a `side` label (Pro-Russian / Pro-Ukrainian / Neutral) and a continuous leaning `score`. No reactions field listed [V] — [Zenodo 16949193](https://zenodo.org/records/16949193)
- Bawa et al., "Telegram as a Battlefield" (ICWSM 2025): 404 pro-Kremlin channels with 4,109,645 posts and 114 anti-Kremlin channels with 1,117,768 posts; download location not found [S] — [ICWSM](https://ojs.aaai.org/index.php/ICWSM/article/view/35939)
- Telegram channel graph: 265,724 channels with post-forward and URL-mention edges (not war-specific) [S] — [Zenodo 14749766](https://zenodo.org/record/14749766)
- Channel list only (no posts): 1,492 channels related to the Russian-Ukrainian war [S] — [Zenodo 14175234](https://zenodo.org/records/14175234)
- TeraGram (large general Telegram dataset): full message text only on request to qualified researchers [S] — [arXiv 2605.15956](https://arxiv.org/pdf/2605.15956)

**Brexit**
- Rizoiu, Khuu, Law, Largeron, "Brexit Means Brexit: Selection Bias, Echo Chambers, and Entrenched Opinion on Reddit" (ECML-PKDD 2026 ADS track). 871K r/Brexit submissions, Nov 2015 - Feb 2021, 5,024 crowd-annotated stance labels (agreement 0.804), continuous polarity over 27 political periods. arXiv abstract page gives no dataset URL [V] — [arXiv 2603.07509](https://arxiv.org/abs/2603.07509)
- Calisir & Brambilla, "The Long-Running Debate about Brexit on Social Media" (ICWSM 2020): Twitter, Jan 2016 - Sep 2019, with stance-classifier output, sentiment and bot scores; on Harvard Dataverse [S]; the Dataverse page returned empty content when fetched, so files / text-vs-ID status are unverified [F] — [doi:10.7910/DVN/KP4XRP](https://doi.org/10.7910/DVN/KP4XRP); [ICWSM paper](https://ojs.aaai.org/index.php/ICWSM/article/view/7349)
- Minici et al. Brexit dataset (used in "Cascade-based echo chamber detection", CIKM 2022): follow graph + tweets with a polarity label + per-tweet retweet chain (set of users who retweeted). Requires D4Science login; "research only" [S] — [D4Science/SoBigData](https://ckan-sobigdata.d4science.org/dataset/brexit_dataset)
- Grčar et al. "Brexit stance annotated tweets": over 4.5M tweet IDs machine-labelled for Brexit stance [S] — [B2FIND](https://b2find.eudat.eu/dataset/b58c49ae-85d6-5c26-855f-980056a9bcdf)
- #brexit hashtag tweets, May-Aug 2016 [S] — [Zenodo 263584](https://zenodo.org/record/263584)

**Other non-US topics**
- Brazil 2022 election, ITED-Br (UFSCar, PLOS ONE 2025): about 282M tweets, released dehydrated (anonymised tweet and user identifiers only), on GitHub [S] — [PMC11790155](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11790155/)
- Brazil 2022, Tweet_Eleições_2022 (BraSNAM): tweets collected via the Twitter API, one 211.6 MB zip on Zenodo, published 17 May 2024 [S] — [Zenodo 11206577](https://zenodo.org/records/11206577)
- Brazil 2022 retweet network (Univ. São Paulo): over 15M tweets, 88.4% retweets, GML graph format [S] — [Mendeley Data x7ypgrzr3m](https://data.mendeley.com/datasets/x7ypgrzr3m/2)
- Chile constitutional plebiscites 2020 and 2022: two large Twitter datasets with retweet/interaction-based stance inference; shares tweet IDs for rehydration [S] — [arXiv 2303.15532](https://arxiv.org/pdf/2303.15532)
- Chile 2020 plebiscite characterisation with retweet/reply/quote networks and an account-level stance classifier; 32% of tweets are retweets [S] — [arXiv 2203.04135](https://ar5iv.labs.arxiv.org/html/2203.04135)
- Catalan Referendum Twitter corpus (Jiménez-Zafra et al., 2021): 46,962 tweets from a single day (1 Oct 2017), one 3.1 MB CSV with retweet counts; no stance labels [S] — [Zenodo 4750661](https://zenodo.org/records/4750661)
- Catalonia Independence Corpus (Zotova et al., 2020): Spanish and Catalan tweets from 2018-2019 labelled AGAINST / FAVOR / NEUTRAL; about 2,000 test and validation examples per language; CC BY-NC-SA 4.0 [S] — [Hugging Face](https://huggingface.co/datasets/community-datasets/catalonia_independence/commit/cf24d44e517efa534f048e5fc5981f399ed25bee)
- Israel-Hamas, IsamasRed (Chen, He, Burghardt, Zhang, Lerman; ICWSM 2024): Reddit, nearly 400,000 conversations and over 8M comments, Aug - Nov 2023; download URL and labels not shown on the abstract page [V] — [arXiv 2401.08202](https://arxiv.org/abs/2401.08202)
- Israel-Hamas cross-platform set (arXiv 2601.02367): 187,033 Telegram messages from 19 channels, 2,134,070 Reddit comments, 2,001 tweets, Oct 2023 - Sep 2025, described as FAIR-compliant; availability not verified [S] — [arXiv 2601.02367](https://arxiv.org/html/2601.02367v1)
- Indian farmers' protest, Kaggle "Farmers Protest Tweets": about 1,000,000 #FarmersProtest tweets by about 170,000 users, 1 Nov 2020 - 21 Nov 2021, tweet file + user file, full CSV [S, via a mirror] — [Baselight mirror of Kaggle dataset](https://baselight.app/u/kaggle/dataset/prathamsharma123_farmers_protest_tweets_dataset_csv)
- Indian farmers' protest, tractor2twitter: 50,351 tweets, 206,946 retweets, 23,203 users around the Jan 2021 Red Fort events [S] — [arXiv 2104.13352](https://arxiv.org/abs/2104.13352v2)
- Weibo-COV (Hu et al., 2020): 40,893,953 Weibo posts, 1 Dec 2019 - 30 Apr 2020, from about 20M active users, includes interaction info and repost network, user/post IDs anonymised, download after a data use agreement [S] — [arXiv 2005.09174](https://arxiv.org/pdf/2005.09174)

### Inferences
- None of the belief-embedding / opinion-dynamics method papers gives us a new non-US corpus that satisfies (a)-(d). Eurovision 2016 from InfoVGAE is the only non-US one, and it is a reduced version of a short event.
- The Helsinki Telegram corpus is the strongest "paper-released" complement to our existing Russia-Ukraine Twitter data: full text, 8.5 years, timestamps, channel-level side labels. Its endorsement signal is channel-forwards-channel (4,687 actors), not user-retweets-post, so the "user" set is two to three orders of magnitude smaller than a Twitter corpus and consists of broadcasters rather than ordinary users.
- The D4Science Brexit set (Minici et al.) matches our data model most closely (per-tweet retweeter sets + polarity labels + follow graph) but is login-gated; whether retweet events carry individual timestamps is not stated in what I saw.

### Gaps
- InfoVGAE / UIUC (Abdelzaher group) Russia-Ukraine, Philippines/EDCA and Venezuela datasets: I found no public release. The repo holds only election / eurovision / bill. These appear to be internal (DARPA-programme) data; this is my reading of the absence, not a statement I found.
- Kaggle "Ukraine Conflict Twitter Dataset": page did not render. "Sunset" in the title suggests collection has stopped; whether the full-text CSVs are still downloadable needs a logged-in check. Columns (per-user retweet rows vs only retweet counts) unverified.
- Harvard Dataverse Brexit (KP4XRP): files, size, text-vs-ID not verified.
- Rizoiu et al. r/Brexit stance labels: release URL not found on the abstract page; check the PDF.
- Not checked in this session (no sources gathered, so not asserted): Garimella et al. controversy datasets; Bastos & Mercea Brexit botnet data; Scottish referendum 2014; Hong Kong 2019 protests (incl. Twitter's state-operation archives); French / German / Italian / Spanish / Indian / Israeli election Twitter sets; COP / climate retweet datasets; Koo; Mastodon; Gab / Voat; Pushshift Telegram; TGDataset; Internet Archive Twitter Stream Grab; SoMaR; GESIS. These need a follow-up pass.

---

## 2. Which datasets have full text + per-user repost events with timestamps, downloadable today without the Twitter API? (Ranking; Bluesky in detail)

### Takeaway
Tweet-ID-only releases should be treated as unusable: academic X API access ended in 2023 and hydration tools no longer work. The candidates that are directly downloadable today with text, timestamps and an endorsement signal are, in order: Bluesky dumps (true per-user repost/like events), the Helsinki Telegram war corpus (channel forwards), Reddit dumps (reply structure only, no per-user endorsement), and a few full-text Kaggle Twitter CSVs whose current status I could not verify.

### Cited Findings

**X/Twitter rehydration status**
- A 2026 Big Data & Society paper states rehydration of tweets "is no longer feasible" [S] — [SSRC MediaWell summary](https://mediawell.ssrc.org/?p=515380)
- GMU library guide: Hydrator is "no longer a useful application"; its application keys were rescinded by Twitter [S] — [GMU InfoGuide](https://infoguides.gmu.edu/social-media/twitter)
- Vendor blogs (marketing, low reliability) say the Academic Research track stopped in mid-2023 and that X moved to pay-per-use pricing with no free tier in Feb 2026 [S] — [Sorsa](https://api.sorsa.io/blog/historical-twitter-data); [Xpoz](https://www.xpoz.ai/blog/comparisons/twitter-x-data-access-options-compared-2026/)

**Bluesky dumps**
- Failla & Rossetti, "'I'm in the Bluesky Tonight': Insights from a year worth of social data" (PLOS ONE 2024; arXiv 2404.18984). Zenodo v3 (16 Jan 2025): open, licence "Bluesky ToS", 22.0 GB. Files: `user_posts.tar.gz` 19.5 GB, `interactions.csv.gz` 1.0 GB, `graphs.tar.gz` 891.2 MB, `followers.csv.gz` 491.3 MB, `feed_posts_likes.tar.gz` 35.4 MB, `feed_posts.tar.gz` 16.4 MB, `feed_bookmarks.csv` 552.8 kB. Over 4M users (81% of accounts at the time), 235M posts. Accounts created after 21 Mar 2024 are not in the data. Interactions (reply / repost / quote) carry a date; feed likes carry a like timestamp; "object timestamps have been coarsened" (granularity not stated on the page). Earlier versions are restricted after removal requests [V] — [Zenodo 14669616](https://zenodo.org/records/14669616); [arXiv 2404.18984](https://arxiv.org/abs/2404.18984)
- The interaction file is an edge list with user_id, replied_author, thread_root_author, reposted_author, quoted_author, date [S] — [arXiv 2404.18984 HTML](https://arxiv.org/html/2404.18984v1)
- `tiagozip/bluesky` (Hugging Face): gated, licence "other"; card says 550M+ posts and 490M+ follow records from almost 6M accounts since Nov 2022, read from the firehose, one parquet per month (`data/posts/YYYY-MM.parquet`), updated monthly; last modified 12 Nov 2026. Card was truncated in what I could see, so I could not confirm whether like / repost configs exist [V, partial] — [hf.co/datasets/tiagozip/bluesky](https://hf.co/datasets/tiagozip/bluesky)
- `labofsahil/bluesky-datatset` (Hugging Face): 4,537.1M rows, 92.7 GB parquet, 4 columns: `did_id` (int), `rkey`, `created_at` (UTC microsecond timestamp), `subject_id` (int). Card cites Balduf et al. IMC 2024. This is a timestamped actor -> subject edge table (schema fits likes / reposts / follows; which one is not stated in what I saw), with no text [V] — [hf.co/datasets/labofsahil/bluesky-datatset](https://hf.co/datasets/labofsahil/bluesky-datatset)
- Balduf et al., "Looking AT the Blue Skies of Bluesky" (IMC 2024; arXiv 2408.12449): corpus of 5,523,919 users, 225,461,969 posts, 40,398 feed generators; collection tools at mrd0ll4r/bluesky_downloader (GPL-3.0); I found no official dataset link [S] — [arXiv 2408.12449](https://www.arxiv.org/abs/2408.12449v2)
- `hallofstairs/bluesky` (Hugging Face): user events (likes, follows, blocks, other) from Nov 2022 to July 2023, JSONL with createdAt / $type / did / uri, Apache-2.0, 178 MB [V] — [hf.co/datasets/hallofstairs/bluesky](https://huggingface.co/datasets/hallofstairs/bluesky)
- Post-text-only Hugging Face samples (no engagement events): alpindale 2M (Apache-2.0, Nov 2024), withalim 8M (27 Nov - 1 Dec 2024), Aranym 40M (CC0), DSULT-Core 298M, itsmebatuhan 10.1M in 15 languages [V, search listing] — [alpindale/two-million-bluesky-posts](https://hf.co/datasets/alpindale/two-million-bluesky-posts); [Aranym/40-million-bluesky-posts](https://hf.co/datasets/Aranym/40-million-bluesky-posts); [DSULT-Core/bluesky-298-million-Posts](https://hf.co/datasets/DSULT-Core/bluesky-298-million-Posts); [itsmebatuhan/bluesky-10m-posts-15-languages](https://hf.co/datasets/itsmebatuhan/bluesky-10m-posts-15-languages)
- Indiana University OSoMe: a "Day 1 Archive" snapshot (Nov 2022 to about 30 Apr 2024) and a firehose archive from Aug 2023 to present, updated daily; both by data request, IRB review asked [S] — [IU Research Data Catalog](https://researchdatacatalog.iu.edu/concern/data_sets/1b894441-3bff-4077-bd3d-4c03eb86676c?locale=en); [OSoMe data resources](https://osome.iu.edu/resources/data-resources-bak)
- Evidence that non-US events are visible on Bluesky: Quelle et al. use Brazil's court-ordered X suspension as a natural experiment on 276,431 academics [S] — [arXiv 2505.24801](https://arxiv.org/abs/2505.24801v2); an SBC paper studies Bluesky political discourse in the 2024 Brazilian municipal elections after the X ban [S] — [SBC BraSNAM](https://sol.sbc.org.br/index.php/brasnam/article/download/36384/36171); a WebMedia 2025 paper has only 10,739 Bluesky posts vs 162,564 X posts on the 2024 Brazilian climate crisis [S] — [SBC WebMedia](https://sol.sbc.org.br/index.php/webmedia/article/download/38005/37783)

**Telegram**
- Helsinki war-channel corpus (details in section 1): open, CC BY 4.0, 49 GB, 79.6M posts with text and dates, 18.2M forward events [V] — [Zenodo 16949193](https://zenodo.org/records/16949193)

### Ranking against requirements (a)-(d)

| Rank | Dataset | Text | Endorsement events | Timestamps | Topic span | Labels | Access | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | Bluesky firehose-derived dumps (`tiagozip/bluesky` for text + an engagement table, or own backfill) | yes (posts config) | per-user likes / reposts exist in the protocol; presence in this HF repo unconfirmed | yes | Nov 2022 - Nov 2026 | none | HF gated | partly [V] |
| 2 | Failla & Rossetti Bluesky (Zenodo 14669616) | very likely (19.5 GB `user_posts`), not stated on the page | per-user repost / quote / reply edges with date; likes only for feed posts | yes, coarsened | to Mar 2024 only | sentiment fields only | open | [V] |
| 3 | Helsinki Telegram war channels (Zenodo 16949193) | yes | channel -> channel forwards, 18.2M | yes | 2015-09 to 2024-03 | side + score for 3,074 channels | open, CC BY 4.0 | [V] |
| 4 | Reddit via Arctic Shift (section 3) | yes | none per user (replies + aggregate score only) | yes | 2005-06 to 2026-10 | none (r/Brexit labels if released) | torrent | [V] |
| 5 | Kaggle full-text Twitter CSVs (Ukraine Conflict; Farmers Protest) | claimed yes | probably retweet counts, per-user retweet rows unverified | claimed yes | Feb 2022 - Jun 2023; Nov 2020 - Nov 2021 | none | Kaggle login | [F]/[S] |
| 6 | Brexit D4Science (Minici et al.) | tweets enriched with polarity | per-tweet retweeter sets + follow graph | unverified | unverified | polarity labels | login, research only | [S] |
| 7 | Brazil 2022 retweet network (Mendeley), Tweet_Eleições_2022 (Zenodo) | Zenodo: likely; Mendeley: graph only | Mendeley: retweet graph (GML) | unverified | 2022 campaign | none | open | [S] |
| 8 | Weibo-COV | yes | repost network | unverified | Dec 2019 - Apr 2020 | none | DUA | [S] |
| - | ID-only: Chen & Ferrara, Shevtsov, ITED-Br, Chile plebiscites, Grčar Brexit, VoynaSlov VK | no | no | - | - | - | - | not usable without X / VK API |

### Inferences
- Bluesky is the only platform where our exact data model (user i reposts or likes post j at time t, with text of j) is public and reproducible end to end. Because every account's repository is public, a self-built backfill is also possible if the gated HF dump lacks likes / reposts; this follows from the firehose / repository-API collection described by Balduf et al. and the HF cards, not from a test I ran.
- Time-coverage constraint for the open Zenodo dump: it stops at March 2024, so of the suggested non-US topics it can only cover Israel-Gaza (Oct 2023 - Mar 2024). The Brazil X ban (Aug - Sep 2024), the UK general election (Jul 2024) and the German federal election (Feb 2025) all need a dump extending past mid-2024, i.e. `tiagozip/bluesky`, the OSoMe firehose archive (by request), or a self-built backfill.
- The `tiagozip` card's "almost 6 million accounts" is far below Bluesky's total user base, so it is a subset of accounts; coverage of Brazilian or German users must be checked before committing.
- Population caveat: the Brazil climate-crisis comparison (10.7K Bluesky posts vs 162.6K X posts) suggests topic volume on Bluesky can be an order of magnitude below X even for Brazil; expect thin per-user histories and a left-leaning, one-sided population for many topics, which weakens two-sided stance dynamics.
- The Telegram corpus gives long, dense, labelled histories but for about 4.7K channels; it fits a "media-actor belief" setting better than a "mass user" one.

### Gaps
- Whether `tiagozip/bluesky` includes like and repost configs, its licence text, and gating conditions: needs a logged-in look at the full card.
- What exactly `labofsahil/bluesky-datatset` rows are (likes vs reposts vs follows) and how `did_id` / `subject_id` map to DIDs and post URIs; without that mapping it cannot be joined to text.
- Coarsening granularity of timestamps in the Failla & Rossetti dump (day? hour?) and confirmation that `user_posts` holds raw text and a language tag.
- Per-topic volume on Bluesky for UK election 2024, Israel-Gaza, German election 2025: I found no dataset or count; must be measured by keyword / language filtering of a dump.
- Mastodon, Koo, VK open dumps: not searched.

---

## 3. Reddit: current availability of Pushshift-style dumps and long-span non-US political subreddits

### Takeaway
Reddit data is fully available through the Arctic Shift project: monthly torrents on Academic Torrents run from 2005-06 through 2026-10, and a web download tool serves single subreddits or users. Reddit gives text, timestamps and reply trees but no per-user endorsement events, so it cannot directly replace retweet data.

### Cited Findings
- Arctic Shift `download_links.md` lists a combined archive 2005-06 to 2025-12 (about 3.8 TB, Academic Torrents id `3d426c47c767d40f82c7ef0f47c3acacedd2bf44`), earlier combined archives to 2024-12 and 2023-12, and monthly zst torrents for every month from 2024-01 through 2026-10 (latest id `cad23a4958be1af511a0f85d7cdb6b5ff50ea972`, with a note on possible small JSON schema differences) [V] — [arctic_shift/download_links.md](https://github.com/ArthurHeitmann/arctic_shift/blob/master/download_links.md)
- Per-subreddit torrent: "2005-06 to 2023-12, top 40k subreddits", id `56aa49f9653ba545f48df2e33679f014d2829c10` listed on the same page [V for the listing]; the Academic Torrents detail page returned HTTP 404 when I fetched it, so current reachability and per-subreddit file sizes are unverified [F] — [arctic_shift/download_links.md](https://github.com/ArthurHeitmann/arctic_shift/blob/master/download_links.md)
- For single subreddits or users after 2023, the maintainer points to a web download tool and a search UI; a "(limited)" API is documented in the repo [V] — [Download tool](https://arctic-shift.photon-reddit.com/download-tool); [arctic_shift README](https://github.com/ArthurHeitmann/arctic_shift)
- A subreddit metadata / rules / wikis dump for 2025-01 also exists [S] — [Academic Torrents 5d0bf258...](https://academictorrents.com/details/5d0bf258a025a5b802572ddc29cde89bf093185c?stats=True)
- The Arctic Shift API has no uptime guarantees and its aggregations may lag hours to days [S] — [Arctic Shift docs mirror](https://docsearch.algolia.com/mcp/docs/repo/arthurheitmann/arctic_shift)
- Existing Reddit topic datasets that could seed labels: r/Brexit, 871K submissions Nov 2015 - Feb 2021 with 5,024 stance labels [V] — [arXiv 2603.07509](https://arxiv.org/abs/2603.07509); IsamasRed, 8M comments Aug - Nov 2023 [V] — [arXiv 2401.08202](https://arxiv.org/abs/2401.08202)

### Inferences
- Practical route for us: take r/brexit, r/europe, r/worldnews, r/ukraine, r/IsraelPalestine, r/india, r/canada, r/australia, r/de, r/france, r/changemyview from the top-40k per-subreddit torrent (to 2023-12), then extend to 2026-10 either with the download tool or by filtering the monthly dumps. This matches how we presumably obtained r/ukpolitics and r/unitedkingdom.
- Reddit has no public per-user vote record; the nearest endorsement proxies are (i) replying / agreeing in a thread, (ii) the aggregate comment score, (iii) subreddit participation. Any Reddit set needs a text-stance model rather than an endorsement matrix. This is a platform property I am stating from general knowledge, not from a page fetched here.
- The Rizoiu et al. finding (future-stance prediction on r/Brexit is confounded by user attrition; persistent users barely change) is directly relevant to our "do single users change stance" question and argues for evaluating population-level forecasts with attrition handled explicitly — [arXiv 2603.07509](https://arxiv.org/abs/2603.07509)

### Gaps
- Sizes (comments, users, first-post date) for each named subreddit were not retrieved; the per-subreddit torrent page was unreachable.
- "the-eye" mirror and the original Pushshift files.pushshift.io status: not checked.
- Whether scores in the dumps are final or captured shortly after posting (affects use of score as an endorsement proxy): `file_content_explanations.md` in the repo was not opened.

---

## 4. Datasets with stance labels over time (temporal stance datasets)

### Takeaway
Labelled temporal stance data on non-US topics is scarce and small: thousands of labelled items against millions of unlabelled ones, and the Twitter ones are ID-only. The best immediately usable labelled resources are channel-level side labels in the Telegram war corpus and (if released) the r/Brexit crowd labels; elsewhere, LLM annotation of our own corpora remains necessary.

### Cited Findings
- r/Brexit (Rizoiu et al., ECML-PKDD 2026): 5,024 crowd-labelled submissions, agreement 0.804, spanning Nov 2015 - Feb 2021 and 27 periods [V] — [arXiv 2603.07509](https://arxiv.org/abs/2603.07509) (a search summary gave 5,895 annotated posts; the abstract page says 5,024 — conflicting counts, probably different versions)
- Telegram war channels: `side` (Pro-Russian / Pro-Ukrainian / Neutral) and continuous `score` for 3,074 channels, plus lexical indicators (e.g. svo, slava, antirus, antiukr, toxic) [V] — [Zenodo 16949193](https://zenodo.org/records/16949193)
- Brexit Twitter, Calisir & Brambilla: classifier-predicted stance over Jan 2016 - Sep 2019 [S] — [ICWSM 2020](https://ojs.aaai.org/index.php/ICWSM/article/view/7349)
- Brexit Twitter, Grčar et al.: over 4.5M tweet IDs with machine-assigned stance [S] — [B2FIND](https://b2find.eudat.eu/dataset/b58c49ae-85d6-5c26-855f-980056a9bcdf)
- COVID-19 vaccination attitudes, Western Europe (Chen et al., Data in Brief 2022): 2,198,090 tweet IDs from 54,381 users in France, Germany, Belgium, Luxembourg, 20 Jan 2020 - 15 Mar 2021; 17,934 tweets manually annotated with the author's vaccination stance; Zenodo, IDs only [S] — [paper PDF](https://satoss.uni.lu/jun/papers/DIB22.pdf)
- Catalonia Independence Corpus: about 10K-scale tweets in Spanish and Catalan, 3-way stance, 2018-2019, text included, CC BY-NC-SA 4.0; no user or timeline structure reported [S] — [Hugging Face](https://huggingface.co/datasets/community-datasets/catalonia_independence/commit/cf24d44e517efa534f048e5fc5981f399ed25bee)
- Chile plebiscites: user-level stance inferred from interactions with minimal supervision for 2020 and 2022 [S] — [arXiv 2303.15532](https://arxiv.org/pdf/2303.15532)
- SINN sample: 100 users with manually annotated opinion labels over time (US abortion topic, no text) [V] — [mayaokawa/opinion_dynamics](https://github.com/mayaokawa/opinion_dynamics)
- SPINOS (Reddit stance intensity, 2022) is mentioned as a reference dataset in the benchmark literature [S] — [arXiv 2511.18616](https://arxiv.org/pdf/2511.18616v2)

### Inferences
- No dataset I found combines (a) per-user endorsement events, (b) long non-US topic span and (d) human stance labels in a form downloadable today. Our current practice of LLM-annotating a subset is consistent with what the field does.
- The Telegram side labels are per channel and static, so they support validating a learned belief axis but not measuring stance change.

### Gaps
- CoVaxNet, ClimaConvo, "Will-They-Won't-They", P-Stance, SemEval-2016 Task 6, X-Stance, and Russia-Ukraine stance sets: my one search for vaccine-stance names returned none of them, and I did not run separate searches. Not verified here; several are US or non-social-media and belong in the excluded list anyway (P-Stance, WT-WT, SemEval-2016 are US-centred; X-Stance is Swiss voting-advice text, not social media).
- I found no public dataset with LLM-annotated stance over time on a non-US topic.

---

## 5. Benchmarks for opinion-dynamics prediction or population-level stance forecasting

### Takeaway
There is no established benchmark for forecasting population stance distributions from social traces. The nearest items are LLM-oriented (MindVote, DEBATE, a Debate.org belief-prediction study) plus one validation paper that scores opinion-dynamics models by Wasserstein distance between predicted and observed opinion distributions, which is close to our own evaluation.

### Cited Findings
- MindVote (AAAI 2026; arXiv 2505.14422): benchmark built from social media polls; evaluates 15 LLMs on predicting the full opinion distribution; reports that survey-fine-tuned models do worse than general models [S] — [arXiv 2505.14422](https://arxiv.org/html/2505.14422v5); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40525)
- DEBATE (arXiv 2510.25110): benchmark for opinion dynamics in role-playing LLM agents in multi-agent discussions; next-message and rollout evaluation with stance-alignment and convergence metrics; reports over-convergence relative to humans [S] — [arXiv 2510.25110](https://arxiv.org/html/2510.25110v4)
- ETH Zürich validation paper (arXiv 2602.00876): argues prediction is rarely used to test opinion-dynamics models; measures error as Wasserstein distance between opinion distributions over time; finds real-world dynamics incompatible with the tested models [S] — [arXiv 2602.00876](https://arxiv.org/pdf/2602.00876)
- Belief prediction with chronological splits on Debate.org (arXiv 2511.18616) [S] — [arXiv 2511.18616](https://arxiv.org/pdf/2511.18616v2)
- r/Brexit study: current polarity is the strongest predictor of future polarity; user attrition biases future-stance prediction [V] — [arXiv 2603.07509](https://arxiv.org/abs/2603.07509)
- SINN's evaluation data (the nearest thing to a shared testbed) is not released beyond a 100-user sample [V] — [mayaokawa/opinion_dynamics](https://github.com/mayaokawa/opinion_dynamics)
- Later neural opinion-dynamics work exists (e.g. "Advancing Opinion Dynamics Modeling with Neural Diffusion-Convection-Reaction Equation", arXiv 2602.05403) [S, title only] — [arXiv 2602.05403](https://arxiv.org/pdf/2602.05403)

### Inferences
- A non-US, endorsement-based forecasting benchmark does not exist; assembling one (e.g. our UK / Russia-Ukraine corpora plus a Bluesky topic and the Telegram corpus) would itself be a contribution.
- The Wasserstein-over-time protocol in arXiv 2602.00876 is the closest published precedent for our sliced-Wasserstein / MMD scoring; that paper should be read for its datasets, which I did not open.

### Gaps
- Which datasets arXiv 2602.00876 and arXiv 2602.05403 evaluate on, and whether they are public, was not checked.
- Whether MindVote and DEBATE data are released and under what licence was not verified.

---

## Excluded (US-only or US-centred), listed for completeness
- SINN Twitter #BlackLivesMatter and #Abortion, and its two political subreddits — [arXiv 2207.03990](https://arxiv.org/pdf/2207.03990)
- InfoVGAE US election Twitter and Voteview Congress bill data — [jinningli/InfoVGAE](https://github.com/jinningli/InfoVGAE)
- P-Stance, Will-They-Won't-They, SemEval-2016 Task 6, Truth Social, and (mostly US) Gab / Voat: named in the brief, not researched here.
