# Motion & visual reference: analysis

**Source:** Pinterest video pin by Can Uzun, <https://pin.it/6ejBW4m64> (pin 935482153865056813).
**File inspected:** the pin's own MP4 (`v1.pinimg.com/.../01c1124b..._720w.mp4`), 99.7 s, 720×540, 30 fps, H.264, no audio.
**Method:** FFmpeg. Scene-change detection (no hard cuts; it is one continuous screen recording), per-second motion energy, 1 fps contact sheets of the whole video, then 8–30 fps timestamped strips and crops of the key moments.

The video is a scroll-through of a dark marketing landing page for a trading product ("Fxology"). We borrow its **visual and motion language**, not its brand, logo, copy or content.

---

## 1. Section map (timestamps)

| Time | Section | What moves |
|---|---|---|
| 0.0–2.3 s | Hero: "No Time Limit Prop Firm / Conquer the market" | Load sequence (see 3.1) |
| 5.2–7.5 | "Traders from more than 150 countries…" + 4 stats | Heading word reveal, **count-up numbers**, grid lines light up |
| 7.5–10 | Stats grid | **Cursor-lit grid**: the grid lines nearest the pointer glow |
| 9.5–13 | "Swap-free for 28 pairs and all metals" | **Giant text, scroll-linked horizontal travel**, per-letter vertical stagger on entry |
| 11–15 | "Our Capital / Your Success" + 3D wireframe + price ticker | Ambient 3D, ticker strip |
| 15–19 | "Start earning" ×6 + glass helix | 3D object, repeated type |
| 19–27 | "How does it works?" 3 steps | Stacked cards swap per step, step indicator |
| 26–30 | "Payouts / Certificates" | Giant words slide apart, tilted card in the middle |
| 30–35 | Pricing table | **Highlighted column** (glow border + gradient), hover **glare sweep** on buttons, highlight follows the hovered column |
| 36–44 | Program cards (Copper → Diamond) | Card on hover gets a coloured inner glow; next card replaces it |
| 44–49 | Planet horizon + countdown | Glowing arc, shooting stars, ticking digits |
| 49–55 | "Why choose…" bento (4 cards) | Heading word reveal, cards rise in, cursor glow inside cards |
| 55–62 | "Get a refund of UP to…" → "Who we are?" | Giant scroll-linked text, 3D ribbons with floating numbers |
| 62–72 | "Our clients have the potential…" timeline | **Scroll-driven chart**: points light up one by one, stems grow; left paragraphs go grey→white as each step activates |
| 72–75 | Logo CTA | Logo tile glow |
| 75–80 | FAQ accordion | Row hover nudge, expand/collapse, a glowing corner bracket travels along the edge |
| 80–84 | "All in one place" | **Spotlight beam fades in**, product UI rises from below in perspective and flattens |
| 85–88 | Reviews | Cards rise in |
| 88–91 | "Join our traders" | Pulsing light bars around the CTA |
| 91–93 | Blog carousel | Horizontal slide |
| 93–99 | 3D glass discs + "Let's Talk" marquee + footer | 3D, marquee, footer fade |

## 2. Visual language

- **Stage:** near-black charcoal (≈ `#0E1211`, slightly green-tinted), a very faint square grid, thin 1 px hairlines at ~6–8 % white.
- **Light, not colour, is the accent:** one soft vertical **spotlight beam** from the top centre in the hero, a low radial glow pooling under key sections, and a pointer-following glow. Colour sits at low opacity; only small elements are saturated.
- **Accent:** a bright mint green, used for glows, small highlights in headlines ("Firm", "relatively short"), stems and dots, highlighted borders, and CTA arrow chips.
- **Type:** a neo-grotesk (Aeonik/Geist-like), regular weight, tight tracking, large centred headlines in two lines with a faint white glow (text-shadow) and a slight mint tint. Body is small, grey, generous line-height.
- **Controls:** pill shapes everywhere. Primary = solid white pill with a mint square arrow chip; secondary = transparent pill with 1 px light border. Small pill "badge" above headlines.
- **Glass-light cards:** dark translucent surfaces with a 1 px border that glows on the edge nearest the light or the pointer, not drop shadows.
- **Corner brackets:** short glowing L-shaped line fragments on the grid, used as decoration that marks a region.
- **Layout:** mostly centred, one idea per viewport, large negative space, content width ≈ 60 % of the viewport.

## 3. Motion patterns (measured)

### 3.1 Load sequence (0.0–2.3 s)
| t (s) | Event |
|---|---|
| 0.00–0.50 | Black → spotlight beam fades in from the top (opacity, ~500 ms) |
| 0.38–1.50 | Nav items appear left → right, one at a time (~100–125 ms apart); right-side CTA pills fade in ~0.9–1.4 |
| 0.63–1.50 | Headline line 1, **word by word** |
| 0.93–1.60 | Headline line 2, same pattern, starts while line 1 finishes |
| ~1.00 | Badge above headline + primary CTA fade/scale in |
| 0.75→ | Ambient math symbols fade in and drift slowly |
| 1.60–1.90 | Cookie bar slides up from the bottom; social icons pop in one by one |

**Word reveal (30 fps crop):** each word rises from below a clip line at its baseline (the top of the letters appears first), with a slight blur that clears, settling in ≈ 170–250 ms. Word-to-word stagger ≈ 130–170 ms. Ease-out, no overshoot. Line 2 overlaps line 1 by ~1 word.

### 3.2 Section entrance (scroll-triggered, ~0.6–1.0 s)
The same word reveal on each section heading as it enters, then the supporting content (paragraph, cards) fades up ~8–16 px. Cards in a group stagger ~60–100 ms.

### 3.3 Count-up stats
Numbers count from a lower value to the final one while the section enters ($210K → $400K, 2K → 15K, 103 → 150, 12h → 16h) over ≈ 1.8 s, decelerating. The suffix (K+, +, h) stays fixed.

### 3.4 Pointer-reactive light
- A soft radial glow follows the pointer with slight lag.
- Over grids and cards, **the hairlines nearest the pointer brighten** (a cross of light at the nearest intersection) and small particles drift near it.
- Card borders brighten on the side nearest the pointer.

### 3.5 Hover micro-interactions
- **Buttons:** a diagonal glare sweeps across the pill (~250–300 ms) and the border brightens; primary fills slightly lighter.
- **Table columns:** the highlighted column's glow border + gradient fill **moves to the hovered column** (~200 ms).
- **FAQ rows:** row text nudges a few px right, the plus icon brightens.
- **Program cards:** a coloured inner glow blooms from the card's image area.

### 3.6 Scroll-linked motion
- **Giant type** (≈ 12 % of viewport height) travels horizontally in proportion to scroll; on entry the letters arrive with a per-letter vertical stagger.
- **Timeline chart:** as the user scrolls, each data point lights up in order (glowing dot, stem grows upward, connecting segment appears) and the matching paragraph on the left turns from grey to white; past paragraphs dim again.
- **Product reveal:** under a spotlight, a UI screenshot rises from the bottom edge in perspective (tilted back) and flattens as it reaches the centre.

### 3.7 Ambient
Shooting-star streaks, floating particles, slowly drifting symbols, 3D objects (wireframe icosahedron, glass helix, ribbons, glass discs), a pulsing countdown. Smooth (inertial) scrolling throughout.

### Timing summary
| Purpose | Duration | Curve |
|---|---|---|
| Hover glare / border | 200–300 ms | ease-out |
| Column highlight move | ~200 ms | ease-in-out |
| Word reveal (per word) | 170–250 ms, stagger 130–170 ms | strong ease-out |
| Section content rise | 400–600 ms, stagger 60–100 ms | ease-out |
| Beam / spotlight fade | ~500 ms | ease-out |
| Count-up | ~1.8 s | decelerating |
| Load sequence total | ~2.0 s | — |

## 4. Mapping to the Yelp Sentiment dashboard

| Reference pattern | Our equivalent (real data only) | Fit |
|---|---|---|
| Spotlight beam + word-by-word headline load sequence | Overview opening section; same timings, wine beam | Direct |
| Count-up stats in a hairline grid with cursor-lit lines | 6,990,280 raw → 6,298,179 clean · 150,346 businesses · 74.4 % positive · 2005–2022, in a lit hairline grid | Direct |
| Scroll-driven timeline (points light up, paragraphs grey → white) | **Reviews per year 2005–2022**: points light up as you scroll, with the story beside it (growth, 2019 peak, 2020 COVID drop, positive share falling 87.7 % → 70.6 %) | Direct, and more meaningful than in the reference |
| Highlighted pricing column that follows hover | **Model comparison table**: final model (Logistic Regression) column highlighted; highlight follows the hovered model | Direct |
| Giant scroll-linked type | One section divider per page with a real figure ("6.3 million reviews", "96.2 % of negatives found") | Adapted, used once or twice |
| Stacked step cards ("How does it work") | The Spark pipeline on About: raw text → clean → tokens → word pairs → TF-IDF → model, with the real "This is NOT good…" example | Direct |
| Spotlight + product UI rising in perspective | Try It Yourself: the input panel arrives under the beam; the result card rises into place after Analyze | Adapted |
| Button glare sweep, pill buttons, arrow chip | All primary/secondary buttons, example chips, mode switch | Direct |
| FAQ accordion with row nudge | About: limitations and "why Spark / why TF-IDF" answers | Direct |
| Bento cards with inner cursor glow | Error analysis cards (label noise, mixed opinions, sarcasm); data-quality checks | Direct |
| Planet arc, shooting stars, countdown, 3D glass objects, cookie bar, blog carousel | No honest data equivalent: **not reproduced**, or reduced to one faint arc/particles in the hero | Excluded |
| Inertial (hijacked) scrolling | Native scrolling with `scroll-behavior: smooth` for in-page jumps | Excluded: hurts usability in an analysis tool |

## 5. Implementation notes (Streamlit)

- All motion in CSS (`@keyframes`, transitions, `clip-path`, `@property` for count-ups) plus one small script injected with `st.html(..., unsafe_allow_javascript=True)` for: pointer position (CSS variables), IntersectionObserver-triggered reveals and count-ups, and scroll progress for the timeline. No animation libraries.
- Charts that need scroll-linked lighting are drawn as inline SVG from the real tables (not Altair) so each point can be addressed.
- Every animation has a `prefers-reduced-motion` path (fades only, numbers shown at final value).
- The pointer glow and scroll handlers write CSS variables only and are throttled with `requestAnimationFrame`; animated properties are `transform`, `opacity`, `clip-path` and `filter` on small regions.
