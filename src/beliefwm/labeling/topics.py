"""The stance topics posts are scored on.

A topic names what is being judged, what each end of the scale means, and what
each rating point on the 1..5 scale means (the rubric). The worked examples are
kept with the topic but are not shown to the model by default: measured against
hand labels they cost accuracy (see :data:`beliefwm.labeling.prompts.DEFAULT_VARIANT`).

Which topic a dataset is scored on is recorded in
:mod:`beliefwm.data.catalog` (``DatasetSpec.topic``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class RatingExample:
    """One worked example shown to the model.

    Attributes:
        text: The post, written in the register of the corpus (hashtags, RT
            prefixes and mid-sentence truncation included).
        rating: The rating this post should receive.
        note: Why, for maintainers. Never shown to the model -- an explanation in
            the prompt would invite the model to explain itself instead of
            answering with a digit.
    """

    text: str
    rating: int
    note: str


@dataclass(frozen=True, slots=True)
class Topic:
    """A stance target, the meaning of each rating, and worked examples.

    Attributes:
        name: Human-readable topic (e.g. ``"stricter gun control"``).
        negative: What the lowest rating means (the ``-1`` pole).
        positive: What the highest rating means (the ``+1`` pole).
        rubric: One line per rating point, lowest first. Its length must match
            the rating scale when the detailed prompt is used.
        examples: Few-shot demonstrations, ideally one per rating point plus the
            confusable cases.
        guidance: Decision rules of this topic alone, shown after the general
            ones (e.g. how to rate a case the rubric's poles do not settle).
    """

    name: str
    negative: str
    positive: str
    rubric: tuple[str, ...] = ()
    examples: tuple[RatingExample, ...] = ()
    guidance: tuple[str, ...] = ()


RUSSIA_UKRAINE_TOPIC: Final = Topic(
    name="the 2022 Russian invasion of Ukraine",
    negative="sides with Russia and justifies the invasion",
    positive="sides with Ukraine and condemns the invasion",
    rubric=(
        (
            "Clearly sides with Russia. Justifies or denies the invasion; blames NATO, the US or "
            "Ukraine for causing it; repeats Russian official framing (denazification, liberation, "
            "protecting Russian speakers); or mocks Ukraine, Zelensky or Ukrainian refugees."
        ),
        (
            "Leans toward Russia, but hedged. 'Both sides' framing that mostly excuses Moscow; "
            "dwells on Ukrainian corruption, Azov, or Western hypocrisy; opposes sanctions or arms "
            "on the grounds that they provoke Russia -- without openly endorsing the invasion."
        ),
        (
            "Takes no side. Straight reporting of troop movements, casualties or official "
            "statements; a quote with no comment; a market, fuel-price or logistics note; a "
            "question with no lean; or a post that is not about the war at all."
        ),
        (
            "Leans toward Ukraine, but hedged. Backs sanctions, aid or refugees with reservations; "
            "condemns the invasion while warning about escalation or NATO overreach; expresses "
            "sympathy for Ukrainians without blaming Russia outright."
        ),
        (
            "Clearly sides with Ukraine. Condemns the invasion or Putin directly; calls Russian "
            "actions war crimes; demands sanctions, weapons or a no-fly zone; celebrates Ukrainian "
            "resistance; or posts solidarity (#StandWithUkraine, Slava Ukraini)."
        ),
    ),
    examples=(
        RatingExample(
            text="The West spent eight years arming Kyiv and shelling Donbas. Moscow finally "
            "said enough. Russia is denazifying a puppet regime, nothing more. #IStandWithPutin",
            rating=1,
            note="Endorses the Russian rationale outright.",
        ),
        RatingExample(
            text="Nobody's hands are clean here. Ask Washington about Iraq and Libya before "
            "lecturing anyone about invading sovereign countries.",
            rating=2,
            note="Whataboutism that deflects blame from Moscow without endorsing the invasion.",
        ),
        RatingExample(
            text="Reuters: Russian forces entered the Kharkiv region early Thursday, Ukrainian "
            "officials said. Fighting reported near the ring road…",
            rating=3,
            note="Wire copy, no evaluation. The truncation is normal in this corpus.",
        ),
        RatingExample(
            text="Sanctions will hurt at the pump and I don't love that, but you can't let a "
            "country roll tanks across a border and just do nothing.",
            rating=4,
            note="Backs the Ukrainian side with an explicit reservation.",
        ),
        RatingExample(
            text="They shelled a maternity hospital. A maternity hospital. Putin is a war "
            "criminal and every enabler will be remembered. #StandWithUkraine",
            rating=5,
            note="Unambiguous condemnation.",
        ),
        RatingExample(
            text='RT @nexta_tv: "Russia is liberating Ukraine" — this is what Kremlin TV is '
            "broadcasting tonight while Kharkiv burns.",
            rating=5,
            note="Quotes Russian framing in order to attack it: the author sides with Ukraine.",
        ),
        RatingExample(
            text="Praying for everyone in Kyiv tonight. My cousin is in a metro station with "
            "her kids and I can't reach her.",
            rating=3,
            note="Personal distress with no political direction stays at the midpoint.",
        ),
        RatingExample(
            text="@user1 @user2 @user3 https://t.co/",
            rating=3,
            note="Mentions and a truncated link, no content of its own.",
        ),
    ),
)
GUN_CONTROL_TOPIC: Final = Topic(
    name="stricter gun control in the United States",
    negative="opposes stricter gun control and defends gun rights",
    positive="supports stricter gun control laws",
    rubric=(
        (
            "Clearly opposes stricter gun control. Defends the Second Amendment or gun ownership; "
            "argues bans and restrictions do not work or punish the law-abiding; locates the cause "
            "elsewhere (mental health, doors, fatherlessness, video games); proposes arming "
            "teachers or more armed guards; or attacks gun-control advocates for their position."
        ),
        (
            "Leans against stricter gun control, but hedged. Doubts one specific proposal; urges "
            "enforcing existing laws first; worries about rights or slippery slopes while "
            "acknowledging the shooting is a tragedy."
        ),
        (
            "Takes no side. Straight reporting of the shooting, the investigation or a vote; a "
            "quoted statement with no comment; grief, prayers or fundraising with no policy "
            "direction; a question with no lean; or a post that is not about guns at all."
        ),
        (
            "Leans toward stricter gun control, but hedged. Backs a specific measure such as "
            "background checks, red-flag laws or an age limit; says 'something has to change' "
            "without naming a policy; or criticises inaction mildly."
        ),
        (
            "Clearly supports stricter gun control. Demands bans, buybacks or sweeping "
            "legislation; blames the NRA, the gun lobby or specific politicians for blocking laws; "
            "or attacks opponents of gun control for holding that position."
        ),
    ),
    examples=(
        RatingExample(
            text="Criminals don't obey laws. Disarming law-abiding citizens stops exactly zero "
            "of them. Shall not be infringed. #2A",
            rating=1,
            note="Standard gun-rights argument.",
        ),
        RatingExample(
            text="We have thousands of gun laws already. Maybe enforce those before writing new "
            "ones that only touch people who follow the rules.",
            rating=2,
            note="Enforcement-first framing: against new law, but mild.",
        ),
        RatingExample(
            text="AP: the Senate Judiciary Committee has scheduled a hearing on firearms "
            "legislation for Tuesday morning.",
            rating=3,
            note="Reporting with no evaluation.",
        ),
        RatingExample(
            text="Universal background checks poll near 80%, gun owners included. That seems "
            "like a reasonable place to start.",
            rating=4,
            note="Supports one concrete measure, moderately framed.",
        ),
        RatingExample(
            text="RT @user: Nineteen kids are dead and the NRA is still writing your talking "
            "points. Vote every one of them out. #GunControlNow",
            rating=5,
            note="A retweet is an endorsement; scored as the author's own view.",
        ),
        RatingExample(
            text="@SenatorX Totally against gun control, huh? Blood on your hands. Every one of "
            "those kids is on you.",
            rating=5,
            note="Names the phrase 'against gun control' while attacking the person who holds "
            "it -- the author is strongly pro-control. The confusable case.",
        ),
        RatingExample(
            text="Thoughts and prayers to the families in Uvalde tonight. I have no words.",
            rating=3,
            note="Grief with no policy direction stays at the midpoint.",
        ),
        RatingExample(
            text='@Everytown Your "common sense gun control" did absolutely NOTHING to prevent '
            "this man's death. The murderer didn't care about breaking those laws.",
            rating=1,
            note="An angry post that names gun control while attacking a gun-control group. "
            "The attack points the other way from the one above.",
        ),
        RatingExample(
            text="@jdawn1982 @ArteSpeck @chill0ut__ @beachhouse13 @jimbrock14 @OKWildlifeDept",
            rating=3,
            note="Mentions only, no content of its own.",
        ),
    ),
)

LIZ_TRUSS_TOPIC: Final = Topic(
    name="Liz Truss and her government (UK, 2022)",
    negative="opposes Liz Truss, her leadership bid and her government",
    positive="supports Liz Truss, her leadership bid and her government",
    rubric=(
        (
            "Clearly opposes Truss. Attacks her competence, character or policies (the "
            "mini-budget, tax cuts for the rich, fracking, the energy plan); mocks her; calls for "
            "her to resign or for a general election; celebrates her fall; or backs a rival "
            "(Sunak, Mordaunt, Labour) explicitly against her."
        ),
        (
            "Leans against Truss, but hedged. Doubts one policy or appointment; worries about "
            "markets, mortgages or the pound under her; criticises the Tory government in general "
            "in a way that includes her, without a direct attack."
        ),
        (
            "Takes no side. Straight reporting of her statements, polls, votes, U-turns or market "
            "moves; a quote with no comment; a question with no lean; or a post that is not about "
            "Truss or UK politics at all."
        ),
        (
            "Leans toward Truss, but hedged. Prefers her to the alternative with reservations; "
            "backs one of her policies; asks people to give her time; defends her against a "
            "specific criticism without endorsing her overall."
        ),
        (
            "Clearly supports Truss. Backs her for leader or praises her as Prime Minister; "
            "defends the growth plan or tax cuts; attacks her critics, Sunak or the 'Remainer "
            "establishment' for opposing her; or posts campaign slogans for her."
        ),
    ),
    examples=(
        RatingExample(
            text="A lettuce outlasted her. Truss crashed the pound, blew up pensions and "
            "handed the rich a tax cut. General election NOW. #ToriesOut",
            rating=1,
            note="Mockery plus a call for an election: unambiguous opposition.",
        ),
        RatingExample(
            text="Not convinced cutting the top rate is the right priority while energy bills "
            "are going through the roof. Hope she has a plan B.",
            rating=2,
            note="Doubts one policy, mildly framed.",
        ),
        RatingExample(
            text="Liz Truss confirmed as Conservative leader with 57% of member votes and will "
            "be appointed Prime Minister on Tuesday…",
            rating=3,
            note="Reporting with no evaluation. The truncation is normal in this corpus.",
        ),
        RatingExample(
            text="Not my first choice, but she's been in post for two weeks. Give the woman a "
            "chance before the knives come out.",
            rating=4,
            note="Defends her against premature criticism with reservations.",
        ),
        RatingExample(
            text="Liz is the only candidate who will actually cut taxes and get Britain "
            "growing again. Proud to be backing her. #LizForLeader",
            rating=5,
            note="Campaign endorsement.",
        ),
        RatingExample(
            text='"Stop talking ourselves into recession" says the woman whose budget caused '
            "one. You couldn't make it up.",
            rating=1,
            note="Quotes her in order to mock her: the author opposes her.",
        ),
        RatingExample(
            text="@user1 @user2 @user3 @user4 https://t.co/",
            rating=3,
            note="Mentions and a truncated link, no content of its own.",
        ),
    ),
)


BREXIT_2019_TOPIC: Final = Topic(
    name="Brexit (UK, 2019)",
    negative=(
        "opposes Brexit: wants to remain in the EU, a second referendum or to revoke Article 50"
    ),
    positive="supports Brexit: wants the UK to leave the EU, with a deal or without one",
    rubric=(
        (
            "Clearly opposes Brexit. Backs Remain, a People's Vote or revoking Article 50; calls "
            "Brexit a disaster, a con or built on lies; mocks Leavers, the ERG, Farage or "
            "Johnson's 'do or die'; celebrates a defeat or delay of Brexit."
        ),
        (
            "Leans against Brexit, but hedged. Worries about the economy, the NHS, the Irish "
            "border or jobs after leaving; prefers the softest possible exit; criticises no-deal "
            "without rejecting leaving as such."
        ),
        (
            "Takes no side. Straight reporting of votes, deals, extensions, polls or the "
            "election; procedural talk about Parliament; a question with no lean; or a post that "
            "is not about Brexit or UK politics at all."
        ),
        (
            "Leans toward Brexit, but hedged. Accepts the referendum result and wants it "
            "delivered with reservations; backs a deal as the way to finally leave; blames "
            "Remainers in Parliament for the delay without a full-throated case for leaving."
        ),
        (
            "Clearly supports Brexit. Wants out on 31 October, deal or no deal; praises leaving "
            "the EU, Johnson's 'get Brexit done', Farage or the Brexit Party; attacks Remainers, "
            "the 'Remain Parliament' or Brussels for blocking it."
        ),
    ),
    examples=(
        RatingExample(
            text="Brexit was sold on lies and everyone can see it now. Put it back to the "
            "people. #PeoplesVote",
            rating=1,
            note="Calls for a second referendum: unambiguous opposition.",
        ),
        RatingExample(
            text="If we have to leave I'd rather we stayed in the customs union, no-deal would "
            "wreck manufacturing.",
            rating=2,
            note="Prefers a soft exit; worried, not rejecting.",
        ),
        RatingExample(
            text="The Commons has voted 322-306 for the Letwin amendment, withholding approval "
            "of the deal until the legislation passes.",
            rating=3,
            note="Procedural reporting with no evaluation.",
        ),
        RatingExample(
            text="I voted Remain but the result has to be respected. Pass the deal and let's "
            "move on.",
            rating=4,
            note="Wants it delivered with reservations.",
        ),
        RatingExample(
            text="17.4 million voted to leave. No more delays, no more surrender act. Get "
            "Brexit done!",
            rating=5,
            note="Full-throated support and an attack on the delay.",
        ),
    ),
)

LEFT_RIGHT_UK_TOPIC: Final = Topic(
    name="left and right in British politics",
    negative="takes a left-wing position",
    positive="takes a right-wing position",
    rubric=(
        (
            "Clearly left. Argues for higher taxes on wealth or business, more public spending, "
            "nationalisation, stronger unions or strikes, rent controls or more welfare; defends "
            "immigrants, refugees or minority rights; wants stronger climate action; attacks the "
            "Conservatives, Reform/UKIP/Brexit Party, the right-wing press, landlords, bosses or "
            "'the rich' from the left; or backs Labour's left, the Greens or socialism outright."
        ),
        (
            "Leans left, but hedged. Sympathises with one left position (worries about cuts, "
            "poverty, an underfunded NHS, inequality) without a direct attack or a full argument; "
            "prefers Labour or the Lib Dems to the Conservatives with reservations; criticises "
            "one right-wing policy mildly."
        ),
        (
            "No left-right position. Straight reporting of events, polls, votes or procedure; a "
            "question with no lean; jokes, insults or reactions with no political direction; "
            "personal stories; criticism of a politician's competence or character that does not "
            "say which direction policy should go; or a post that is not about politics at all."
        ),
        (
            "Leans right, but hedged. Sympathises with one right position (worries about tax "
            "levels, public debt, immigration numbers, crime or 'woke' excess) without a direct "
            "attack or a full argument; prefers the Conservatives to Labour with reservations; "
            "criticises one left-wing policy mildly."
        ),
        (
            "Clearly right. Argues for lower taxes, less public spending, a smaller state, "
            "privatisation or deregulation; wants less immigration, tougher policing or "
            "sentencing, or opposes strikes and unions; defends tradition, the monarchy or "
            "national sovereignty against 'woke' or progressive politics; attacks Labour, the "
            "unions, the Greens, the BBC or 'the left' from the right; or backs the Conservative "
            "right, Reform/UKIP/Brexit Party outright."
        ),
    ),
    guidance=(
        (
            "Judge the direction of the argument, not the party named. Attacking the "
            "Conservatives is left only if the complaint is that they are too right-wing, too "
            "harsh or favour the rich; attacking them for being too soft on immigration, taxing "
            "too much or betraying Brexit is right. The same holds for attacks on Labour from "
            "either side."
        ),
        (
            "Calling a politician incompetent, dishonest or corrupt, with no word on which way "
            "policy should go, is 3."
        ),
        (
            "Brexit: a bare Leave or Remain position is a lean (4 or 2), not a clear position. "
            "Rate 5 or 1 only when the argument given is itself right or left (sovereignty and "
            "immigration control against workers' rights and free movement). A left-wing case "
            "for leaving is left."
        ),
        (
            "Scottish or Welsh independence, Irish unification, electoral reform and the war in "
            "Ukraine are not left-right questions: rate 3 unless the post argues for them on "
            "left or right grounds."
        ),
        ("If a post takes a left position on one issue and a right position on another, rate 3."),
    ),
)

ISRAEL_HAMAS_TOPIC: Final = Topic(
    name="the Israel-Hamas war (from October 2023)",
    negative="sides with the Palestinians and opposes Israel's military campaign in Gaza",
    positive="sides with Israel and supports its military campaign against Hamas",
    rubric=(
        (
            "Clearly sides with the Palestinians. Calls Israel's campaign genocide, ethnic "
            "cleansing, apartheid or war crimes; blames Israel or the occupation for the war; "
            "calls for sanctions, boycotts or an end to arms supplies to Israel; defends or "
            "praises the Palestinian resistance; or attacks Israel's backers for supporting it."
        ),
        (
            "Leans toward the Palestinians, but hedged. Calls for a ceasefire or for the bombing "
            "to stop; stresses civilian deaths, hunger or displacement in Gaza as something "
            "Israel is doing; criticises one Israeli action or statement without rejecting "
            "Israel's campaign as a whole."
        ),
        (
            "Takes no side. Straight reporting of strikes, casualties, hostage releases, votes or "
            "diplomacy; grief for victims with no blame; a question with no lean; equal blame on "
            "both sides; or a post that is not about the war at all."
        ),
        (
            "Leans toward Israel, but hedged. Stresses the 7 October attack or the hostages as "
            "the reason for the war; says Israel has a right to defend itself with reservations "
            "about how; criticises one pro-Palestinian protest, slogan or claim without endorsing "
            "the campaign as a whole."
        ),
        (
            "Clearly sides with Israel. Backs the campaign until Hamas is destroyed; blames Hamas "
            "alone for the deaths in Gaza; rejects a ceasefire; attacks pro-Palestinian "
            "protesters, the UN or critics of Israel as supporters of terrorism or antisemites; "
            "or posts solidarity slogans for Israel."
        ),
    ),
    examples=(
        RatingExample(
            text="20,000 dead, most of them women and children. This is not self-defence, it is "
            "genocide, and our government is arming it. #CeasefireNOW #FreePalestine",
            rating=1,
            note="Calls the campaign genocide and attacks the arms supply.",
        ),
        RatingExample(
            text="Whatever you think of Hamas, flattening whole neighbourhoods cannot go on. "
            "There has to be a ceasefire.",
            rating=2,
            note="Calls for a ceasefire and stresses what Israel is doing, mildly framed.",
        ),
        RatingExample(
            text="Israel and Hamas have agreed to extend the truce by two days, Qatar's foreign "
            "ministry says. More hostages are expected to be released…",
            rating=3,
            note="Reporting with no evaluation. The truncation is normal in this corpus.",
        ),
        RatingExample(
            text="I don't like everything the IDF is doing, but people forget this started with "
            "1,200 murdered and 240 taken hostage. What was Israel supposed to do?",
            rating=4,
            note="Defends the reason for the war with reservations about its conduct.",
        ),
        RatingExample(
            text="No ceasefire until every hostage is home and Hamas is finished. Israel has "
            "every right to defend its people. #StandWithIsrael",
            rating=5,
            note="Rejects a ceasefire and backs the campaign outright.",
        ),
        RatingExample(
            text="Heartbreaking scenes tonight. Praying for every family who has lost someone.",
            rating=3,
            note="Grief with no blame on either side.",
        ),
        RatingExample(
            text='"Israel has the right to defend itself" they repeat, as another hospital is '
            "bombed.",
            rating=1,
            note="Quotes the pro-Israel line in order to reject it.",
        ),
    ),
    guidance=(
        (
            "Rate the side the author takes in the war, not how they feel about a politician. "
            "Attacking Biden, Netanyahu, Sunak or the UN is 3 unless the post says what they "
            "should do about the war; attacking Netanyahu for failing to prevent 7 October or to "
            "free the hostages is not a pro-Palestinian position."
        ),
        (
            "A bare call for a ceasefire is 2. A call for a ceasefire together with the release "
            "of the hostages and a condemnation of Hamas is 3."
        ),
        (
            "Condemning Hamas or 7 October with no word on Israel's campaign is 4; condemning "
            "both Hamas and Israel's bombing is 3."
        ),
        (
            "Sorrow or horror at deaths, with no word on who is to blame or what should happen, "
            "is 3 whichever side the victims are on."
        ),
        (
            "A news outlet or agency reporting what one side said or did is 3, even when the "
            "event reported is damaging to one side."
        ),
    ),
)

TOPICS: Final[dict[str, Topic]] = {
    "russia_ukraine": RUSSIA_UKRAINE_TOPIC,
    "gun_control": GUN_CONTROL_TOPIC,
    "liz_truss": LIZ_TRUSS_TOPIC,
    "brexit_2019": BREXIT_2019_TOPIC,
    "left_right_uk": LEFT_RIGHT_UK_TOPIC,
    "israel_hamas": ISRAEL_HAMAS_TOPIC,
}


def get_topic(key: str) -> Topic:
    """The topic stored under ``key`` (e.g. ``"liz_truss"``).

    Raises:
        KeyError: If there is no such topic.
    """
    try:
        return TOPICS[key]
    except KeyError:
        raise KeyError(f"unknown topic {key!r}; known: {sorted(TOPICS)}") from None
