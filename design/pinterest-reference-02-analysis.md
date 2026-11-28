# Pinterest reference 02: motion analysis

**Source:** https://pin.it/4jTvV9l0m, which resolves to pin `893331276096219337`.

**How it was studied.** I downloaded the pin's own video stream (`expMp4/…_720w.mp4`): 720×720, 23.98 fps, 49.55 s, H.264. I inspected it with FFmpeg:
- contact sheets at 2 fps covering the whole video, every frame timestamped;
- dense strips at 8–12 fps (one frame every 83–125 ms) for eight transitions: 0.3 s, 5.0 s, 12.8 s, 17.6 s, 27.2 s, 33.2 s, 37.8 s and 40.8 s.

The thumbnail was not used. The timings below were read from the timestamps on those frames, so they are accurate to about ±1 frame (≈42 ms).

**What the video is.** A landing page for a fitness app ("fitonist"), filmed as one continuous scroll. It is a dark, product-led page with lavender, mint, yellow and cobalt accents. One idea is shown per screen, and each screen hands over to the next with a short transition.

---

## 1. Section map

| Time | Section | Main motion |
|---|---|---|
| 0.0–1.4 s | Hero, "Start workout today" | The hero card slides up and away; the composition collapses onto one phone; concentric rings expand behind it; a pill nav appears |
| 1.5–5.0 s | Phone + "Get the most accurate workout" | Scroll-linked: the phone drifts up and is cropped; the headline brightens from grey to white as it reaches the centre; a curved connector line draws |
| 5.0–7.2 s | "Create unlimited custom-made workouts" | A deck of coloured chips flies in, rotated and fanned; it straightens into a stack, then unfolds into a vertical list |
| 7.2–10.5 s | List scroll → "Explore 500+ exercises" | The list scrolls inside a clipped panel; it cross-dissolves into rows with thumbnails |
| 11.0–12.5 s | "Define your goal" | The heading rises and brightens with scroll position, then is left behind |
| 12.8–17.6 s | Goal reel | A vertical word reel: the active line is lit (first word in gradient), the others dimmed; it steps up one line at a time; the icon above morphs |
| 17.6–18.9 s | Dark → light | The whole frame brightens black → grey → white in about 250 ms; "Choose your style" with rotated tag chips |
| 19.0–27.0 s | Workout styles | Photo cards arrive diagonally on a tilted conveyor; the title cross-fades with a blur; an icon selector moves its coloured circle |
| 27.0–27.3 s | Light → dark | The reverse fade through grey |
| 27.4–29.5 s | "Track how you're progressing" | A ring's stroke draws clockwise from 12 o'clock with a lavender → mint gradient |
| 30.0–33.0 s | Two pinned panels | Line chart, 120 kg, a "570" achievement badge |
| 33.2–37.6 s | "Synchronized with Apple Watch" | Depth sandwich: watch cards float at several depths and speeds; giant gradient type un-blurs between the layers |
| 37.8–40.5 s | "What people are saying" | A stack of tilted, colourful review cards shuffles: the top card lifts away and the next settles straight |
| 40.8–43.5 s | Pricing | The heading fades up from grey; under the cursor the middle plan becomes a raised surface that grows taller to reveal its features |
| 44.0–46.3 s | CTA "Get unlimited…" | A gradient card rises from below and scales up |
| 46.5–49.5 s | Contact + loop | Form fields; the nav pill returns; the video loops back to the hero |

**Present throughout, from 5 s on:** a small glowing dome (a lavender semi-ellipse) at the bottom centre of the frame. It reads as a scroll cue and position marker.

---

## 2. Motion techniques, measured

### 2.1 Collapse into an object (0.3–1.4 s)
- **0.30–0.75 s:** the full-width gradient hero card translates upward and out of frame, without fading. The two phones in front stay put, so the scene appears to fall back onto one object.
- **0.83–0.92 s:** the composition is a single phone on black. The nav pill fades in at the bottom (≈150 ms).
- **1.08–1.42 s:** two or three concentric rings grow outward from behind the phone and gain opacity (≈350 ms, ease-out).
- **Takeaway:** a big, busy opening resolves into one focal object, and the object then gets a halo. The rings are the "landing" beat.

### 2.2 Scroll-linked brightening (3.5–5.0 s, 11–12.5 s)
- Text sits at about 30–40% opacity (grey) while it is low in the viewport. It reaches full white as it passes the vertical centre.
- Colour is a function of scroll position, not of time.

### 2.3 Deck fan → stack → list (5.0–7.2 s)
- **0.375 s:** one chip appears, rotated about −35°, entering from the upper right.
- **0.50–0.75 s:** more chips fan out behind it (≈6–8° apart) as the deck travels down and left.
- **0.875–1.25 s:** rotation goes to 0°; the chips collapse into a tight stack (cards offset by 2–3 px).
- **1.375 s:** a dark panel fades in behind the stack, so the container arrives after the content.
- **1.5–2.1 s:** the stack unfolds upward into a vertical list, one chip at a time, about 120 ms apart, with ease-out.
- **Heading:** the text on the left fades in as the deck lands.

### 2.4 Word reel (12.8–17.6 s)
- Lines enter one by one, fading up (≈125 ms apart).
- **Active line:** full white, with its first word in a lavender gradient. **Others:** about 35% white.
- **Stepping:** every 1.2–1.5 s the reel moves up one line (≈250–300 ms, ease-in-out). The line that leaves the top fades out as it rises.
- An icon above the reel morphs in step with the active line (toggle → flame badge → bar chart → dots).

### 2.5 Fade through grey, dark ↔ light (17.6–18.9 s and 27.0 s)
- **Order:** content dims first (≈80 ms). Then the whole frame brightens through grey, about #4a → #c8 → #fff, in roughly 250 ms. It is a luminance fade, not a wipe.
- **Ink:** text inverts in sync, from light-on-dark to dark-on-light.
- **On arrival:** small rotated tag chips pop in with overshoot (≈200 ms).
- **Takeaway:** it is used exactly twice, as chapter breaks, so it feels deliberate.

### 2.6 Tilted conveyor (19–27 s)
- Photo cards sit at about −6° to −8° and travel diagonally from bottom right to top left. The current card is level and centred; neighbours are cropped at the frame edges.
- The title cross-fades with a short blur (≈200 ms) as the card changes.
- **Selector:** the active icon gets a filled colour circle, and the colour belongs to that style.

### 2.7 Ring draw (27.4–28.9 s)
- The card fades in first (≈170 ms).
- The stroke draws clockwise from 12 o'clock over ≈1.2 s, ease-out, with a gradient along the stroke.
- The label fades in when the stroke is about half drawn (≈0.6 s in).
- A small dot stepper inside the ring advances.

### 2.8 Depth sandwich (33.2–37.6 s)
- Cards sit on three planes that move at different speeds as the page scrolls; the near plane moves fastest (parallax).
- **1.5–2.0 s:** the giant gradient headline goes from blurred and transparent to sharp.
- Some cards pass in front of the text and others behind it. This layering is what creates the depth.

### 2.9 Shuffle deck (37.8–40.5 s)
- Four cards are stacked with rotations of about ±6–10°, each a different colour.
- **Shuffle:** the top card lifts toward the upper right, turns translucent and leaves. The next card rotates to 0° and comes forward. Each shuffle takes ≈500–600 ms; the remaining cards re-fan.
- Prev/next arrows sit outside the stack.

### 2.10 Raised column (40.8–42.3 s)
- With the cursor over the middle plan, a raised surface appears behind it (≈80 ms fade). It then grows taller (≈330 → 920 ms) to reveal a feature list and two buttons.
- The neighbouring columns do not move.

### 2.11 Rhythm and easing
- **One thing moves at a time.** Objects land first; text follows 100–300 ms later; containers arrive after their content.
- **Beat:** a beat lasts 1.2–2.5 s; transitions between beats take 150–300 ms.
- **Easing:** mostly strong ease-out deceleration. Chips and tags overshoot slightly (spring); reel and ring steps use ease-in-out.
- **Colour:** gradient fill is reserved for the one emphasised word or headline. Everything else is flat white or grey.

---

## 3. Translation to the Yelp dashboard (not a copy)

The fitness app's content is not reused. Its techniques are mapped onto our data and the Black & Wine identity:

| Video technique | Where it goes | What it shows (real data) |
|---|---|---|
| 2.1 Collapse into an object + rings | Overview opening | The full-width count of 6,298,179 reviews shrinks, with scroll, into a single ring: the 74.4% positive share. Echo rings expand when it lands |
| 2.2 Scroll-linked brightening | Section headings and the timeline | Text brightens as it reaches the reading line |
| 2.3 Deck fan → list | City and category rankings | Rows arrive as a fanned deck and unfold into the ranked list |
| 2.4 Word reel | Overview timeline (2005–2022) | The five eras form a reel; the active era is lit and the chart follows |
| 2.5 Fade through grey | One chapter on the Overview: review length | A single "paper" chapter (wine ink on #F5EFF1). It shows how the positive share falls as reviews get longer (v2 `length_buckets`). Used once only |
| 2.6 / 2.9 Shuffle deck | Model Results: "Why it still makes mistakes" | The three error groups from 03_modeling §7.2, as a stack you can shuffle |
| 2.7 Ring draw | Model Results opening; Try It result | Negative recall 96.18%; the live confidence of each prediction |
| 2.8 Depth sandwich | Overview "voices" | Real reviews from v2 `example_reviews`, on three parallax planes around giant type |
| 2.10 Raised column | Model comparison table | The hovered model's column lifts; the final model is raised by default |
| Persistent dome | Every page | A small wine dome at the bottom centre that fills with reading progress |
| Pill nav | Every page | The navigation becomes a floating island instead of a full-width bar |

**Kept deliberately different from the video:**
- **No lavender or cobalt gradients.** Wine is the only accent; teal and amber stay reserved for positive and negative.
- **No bright light theme.** The paper chapter is the only exception, used once.
- **No looping or autoplay animation on data.**
- **Reduced motion:** every scroll-linked effect becomes a static end state.
