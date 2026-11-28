# Creative direction 02: "The Meridian"

This direction replaces the layout and motion of the first dashboard pass. It keeps the Black & Wine identity, Geist with IBM Plex Sans Arabic, every data source and every piece of functionality. The motion source is `design/pinterest-reference-02-analysis.md`; the first reference (`design/motion-reference.md`) remains the base for micro-interactions.

## 1. Audit of the current design (before)

Screenshots: `scratchpad/before/` (desktop 1440, tablet 834, mobile 390).

| Problem | Where | Why it matters |
|---|---|---|
| Every page opens with the same template: a centred badge pill, a glowing h1, a pink beam and a centred lede | All 4 pages | Pages are indistinguishable; this is the most generic part of the UI |
| Content is chopped into identical dark rounded cards with hairline borders | Overview, Model Results, About | The "SaaS card kit": nothing has hierarchy because everything is a box |
| Headlines use text-shadow glows and one pink accent word | All headings | Recognisable AI-generated tells |
| One flat type scale: weight 400 everywhere, h2 ≈ 30 px | Everywhere | No editorial contrast; numbers look like text |
| The same fade-up reveal on every section | Everywhere | Motion carries no information |
| Wine is spent as glow on everything (beam, glows, lit borders) | Everywhere | The accent is diluted and loses its meaning |
| The giant marquee is the only bold idea, and it is disconnected text | Overview, Model Results | It does not visualise anything |
| The timeline's small first years crowd the bottom of the chart; labels collide | Overview | A legibility bug |
| Unused real data: `dashboard_data/v2` holds year × state, 303 cities, length buckets and 500 example reviews | — | The geographic and over-time story is missing |
| Three equal cards ("Why Spark", error cases) | About, Model Results | A banned generic layout |

**Kept** because it works:
- the moving highlight;
- word-mask headline reveals;
- count-ups;
- the scroll-linked timeline;
- the Try It composer and result cards;
- the 2-second pop-up with blur;
- the hairline rank list.

## 2. Concept: The Meridian

Every one of the 6.3 million reviews sits somewhere on a single line, from **Negative** (amber) to **Positive** (teal). That line, the *meridian*, is the spine of the whole experience:

- **Overview:** the review count collapses into a ring split at 74.4%. The timeline shows the meridian drifting year by year. The map colours each state by where it sits against the national line for the chosen year.
- **Model Results:** a probability *is* a position on the meridian. The five notebook test sentences are placed on it. The butterfly chart pulls words toward either end.
- **Try It:** your review lands on the meridian. A marker drops onto the line with a spring, and a confidence ring draws around the verdict.
- **About:** the pipeline is the journey a sentence takes before it gets a position on the line.

Wine is never a sentiment. It is the colour of *structure and attention*: the active item, the reading position, the line itself.

## 3. Tokens

### Colour

| Token | Hex | Role |
|---|---|---|
| `--bg` | #101012 | Page |
| `--ink` | #F5EFF1 | Text, primary marks |
| `--wine` | #76233F | Active state, rule lines, brand |
| `--wine-deep` | #52172D | Curtain, deep surfaces |
| `--wine-hi` | #A64B68 | Highlight edge, focus |
| `--pos` / `--neg` | #2FA39A / #C0803A | Sentiment, on dark surfaces only. Validated: CVD ΔE 12.6, contrast ≥ 3:1 |
| `--paper` | #F3ECE8 | The single inverted chapter |
| `--pos-ink` / `--neg-ink` | #008E83 / #AD5D12 | Sentiment on paper. Validated: chroma ≥ 0.1, contrast ≥ 3:1 |

The validator flagged wine-pink against amber at ΔE 13 (below 15), so wine never appears as a data series next to amber.

### Type: Geist (variable) with IBM Plex Sans Arabic

| Role | Size | Weight | Tracking |
|---|---|---|---|
| Numerals (display) | clamp(72px, 15vw, 220px) | 200 | −0.06em |
| H1 | clamp(40px, 5.6vw, 84px) | 300 | −0.05em |
| H2 | clamp(30px, 3.6vw, 52px) | 300 | −0.045em |
| Body | 15–16 px | 400 | Line height 1.6 |

- **Body line length:** at most 62ch.
- **Labels:** 12.5 px, sentence case; never all caps, never monospace.
- **Weight contrast** (200 against 500) creates the hierarchy, not colour.
- **No text glows.**

### Shape and depth

| Shape | Radius |
|---|---|
| Controls | 999 px |
| Interactive surfaces (composer, results, pop-up, deck cards) | 18–22 px |
| Data marks | 2–4 px |

- **Data sections have no card containers.** They use hairline rules (`--hair`) and whitespace.
- **Elevation** is reserved for things you can act on.

## 4. Layout

Pages are left-aligned on a 12-column editorial grid (max 1200 px). Each page has its own opening.

```
OVERVIEW                                MODEL RESULTS
┌──────────────────────────────┐        ┌──────────────────────────────┐
│ Yelp Open Dataset, 2005–2022 │        │ Logistic Regression    ╭───╮ │
│ Every review, read by        │        │ finds 96.2% of         │96%│ │
│ Apache Spark.      [lede]    │        │ negative reviews.      ╰───╯ │
│ [Try the classifier] [Model] │        │ F1 0.9687 │ AUC │ Acc │ ...   │
│ 6,298,179 ←giant numeral     │        ├──────────────────────────────┤
├── sticky scrub ──────────────┤        │ table · raised column        │
│ numeral shrinks → ring 74/26 │        │ butterfly chart of words     │
│ echo rings · 3 to 1          │        │ shuffle deck of errors       │
├──────────────────────────────┤        │ meridian of 5 test sentences │
│ voices: depth sandwich       │        └──────────────────────────────┘
│ timeline reel (sticky)       │        TRY IT: composer as hero, results
│ PAPER chapter: length        │        land on the meridian + ring
│ tile map × year scrubber     │        ABOUT: phases rail with a drawn
│ ranking deck                 │        progress line, pipeline stepper
└──────────────────────────────┘
```

**Mobile (< 860 px):**
- single column;
- the scrub sequences shorten;
- the depth sandwich keeps only its front plane;
- the tile map becomes a compact grid with the detail panel below it;
- every sticky stage collapses to static flow where it would cover the content.

## 5. Motion system

Choreography rule, from the reference: **one thing moves at a time.** Objects land, then text arrives 100–300 ms later, and containers come after their content.

| Moment | Technique | Timing |
|---|---|---|
| Page change | A wine curtain carrying the page name lifts away (clip-path) | 620 ms, ease-in-out |
| Overview opening | The numeral collapses into a ring, linked to scroll; echo rings on landing | Scroll-linked; rings 450 ms ease-out |
| Section headings | Word-mask reveal, then brightening as they approach the reading line | 640 ms, 110 ms stagger |
| Voices | Three planes of parallax around giant type | Scroll-linked, depth 0.15 / 0.35 / 0.6 |
| Timeline | The reel steps one era; the chart lights that era | 300 ms ease-in-out |
| Paper chapter | The whole frame fades through grey to paper and back | Scroll-linked |
| Tile map | Year scrub: tiles re-colour; the selection rises | 280 ms; play steps every 650 ms |
| Rankings | Deck fan → list | 520 ms + 40 ms stagger |
| Model table | The hovered column lifts | 240 ms |
| Error deck | Shuffle: the top card leaves upper-right, the next settles | 520 ms spring |
| Try It | The marker drops onto the meridian (spring); the confidence ring draws | 900 ms / 1100 ms |
| Pop-up | Unchanged: 2 s with backdrop blur | — |
| Progress dome | Fills with reading progress | Scroll-linked |

**Reduced motion:** the scrub sequences are replaced by their final static states; parallax, curtain and reel stepping are off; colour fades take ≤ 120 ms.

**Performance:**
- one passive scroll listener, batched through `requestAnimationFrame`;
- only `transform`, `opacity` and colour are animated;
- no blur on scrolling content;
- the pop-up backdrop blur is the only `backdrop-filter`, apart from the nav island.

## 6. Review against the brief: what I changed after the first plan

1. **First plan:** a centred hero with a gradient headline on every page.
   **Revised:** each page has its own opening, and only the Overview has a scroll sequence. A centred hero on every page is the default being replaced.
2. **First plan:** a geographic choropleth of the US.
   **Revised:** an approximate *tile map* of the 14 states that hold the reviews, plus Alberta. The dataset covers 14 metro areas, not the whole country, so a full map would be mostly empty, and a mostly empty map overstates coverage.
3. **First plan:** the paper chapter for the model metrics.
   **Revised:** the paper chapter goes to the *review-length* finding. It is a single striking fact (83% positive for short reviews, 42% for very long ones), and it reads well on paper. The model page stays dark and technical.
4. **First plan:** chapter numbers (01/02/03) on the Overview.
   **Revised:** numbering stays only where the content is a real sequence: the five phases and the pipeline steps.
