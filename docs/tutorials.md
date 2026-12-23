---
title: A planet on an envelope
subtitle: "The Earth in formulas you can work by hand, with geophysix: 28 notebooks in seven parts"
short_title: A planet on an envelope
description: "The contents of the geophysix tutorials: 28 notebooks in 12 chapters and seven parts, on the shape of the Earth, its spin, its air, its sea and what crosses the surface, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has to be built first."
---

+++ {"part": "abstract"}

How heavy is the air above your head? How long is a degree, and how big is a pixel? Why does warm water from the Mediterranean sink in the Atlantic? Each of these has an answer that fits on the back of an envelope: a formula, a few numbers, and a sense of how far to trust the result. This series works through 28 of them with [geophysix](https://jejjohnson.github.io/geophysix/), which holds the formulas and the numbers. Nothing here steps forward in time and nothing needs a grid. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 15 notebooks with a ★ are the core path, which goes from the weight of the air to one weather balloon read from the ground up. It needs no code that we don't have. If you only work with maps, read [Part II](#poe-part-2) and [chapter 11](#poe-ch11).

**One point or one column.** This series asks what a formula says at one place, and how far to trust it. Other series take over from there. [From the map to the answer](https://jejjohnson.github.io/geotoolz/map-to-answer/) applies many of these formulas to whole fields, [Follow the methane](https://jejjohnson.github.io/plumax/tutorials/) puts a gas into the air, and [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/) lets things move in time. The [physics course](https://jejjohnson.github.io/geoknowledge/course-physics/) derives the laws.

**Who does what.** geophysix does nearly all of it. Its records hold the numbers (`STANDARD`, `WGS84`, `LINEAR_EOS`), and its functions hold one formula each. It has no solver and no grid, so each notebook also shows where a formula stops being enough and which library goes on from there.

**What the letters mean.** [One table](#poe-symbols) holds the symbols that every chapter shares, and each chapter adds its own before its equations.

**Status.** *New* means the notebook has not been written, and that is all of them today. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#poe-build-list) says what is missing. The numbers under *Where it breaks* come from geophysix's own functions, or from the issue that the chapter names.

(poe-levels-roles)=
## Levels and roles

The whole series is one sentence: **take a place on a turning planet, pick a formula, put in the numbers, and say how far to trust the answer.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what [chapter 1](#poe-ch1) and the capstones of [chapter 12](#poe-ch12) do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [2](#poe-ch2), [5](#poe-ch5), [8](#poe-ch8) to [10](#poe-ch10) | an ellipsoid, dry air, sea water |
| adjective | what is it like, and what does that allow? | [4](#poe-ch4), [6](#poe-ch6) | turning, moist |
| verb | what is done? | [3](#poe-ch3) | measure a distance and an area |
| adverb | how, and what could you swap? | [11](#poe-ch11) | on NumPy or JAX, in single or double precision |
| noun phrase | what holds the answer? | [7](#poe-ch7) | a column of air, in moles on a square metre |
| sentence | what does the whole thing do? | [1](#poe-ch1), [12](#poe-ch12) | a balloon in, a sky with error bars out |

The adjectives say which formula you may use. In dry air the potential temperature stays the same as the air rises, but in moist air that forms a cloud it does not, and you need another one. The adverbs inside the chapters are choices of a record or of an approximation: a ball in place of the ellipsoid, or a straight line in place of a curve.

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [5.2](#poe-ch5) is an adjective (stable), but what you call is `potential_temperature`, one formula. geophysix sits low on the ladder, so only two rungs appear here.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | a record of numbers, such as the constants, an ellipsoid or an equation of state | noun |
| primitive | one formula, as one function | verb |

A dash means that the notebook needs new code (⚒). Where a notebook uses several objects, the column gives the one that carries its idea.

(poe-contents)=
## Contents

The brackets hold the [place](#poe-places).

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                A planet on an envelope (28)        ★ = core path, ⚒ = needs new code
                              ├── I · Before the physics (2): which numbers do we agree on?
L1    sentence                │   └── 1  Guess, then check
L2  ○ sentence     structure  │       ├── ★ 1.1  Weigh the atmosphere with three numbers  [world]
L2  ○ adverb       structure  │       └── ★ 1.2  Same formula, two answers: whose gravity, whose radius?  [world]
                              ├── II · The shape (4): where am I, and how big is this?
L2    noun                    │   ├── 2  Not quite a ball
L3  ○ noun         primitive  │   │   ├── ★ 2.1  Which summit is farthest from the Earth's centre? Latitude, height, x-y-z  [Chimborazo]
L3  ○ noun         primitive  │   │   └── ★ 2.2  How long is a degree?  [Iberia, Svalbard]
L2    verb                    │   └── 3  Distance and area
L3  ○ verb         primitive  │       ├──   3.1  The shortest way across an ocean, and what calling it a ball costs  [North Atlantic]
L3  ○ verb         primitive  │       └── ★ 3.2  How big is a pixel? Cell areas from equator to pole  [Greenland]
                              ├── III · The spin (4): when does turning matter?
L2    adjective               │   └── 4  A turning planet
L3  ○ noun         primitive  │       ├── ★ 4.1  Why drifters loop: the Coriolis parameter and its clock  [Baltic Sea]
L3  ○ adverb       primitive  │       ├──   4.2  Pretend it's flat: the β-plane, and how far it holds  [North Atlantic]
L3  ○ adjective    primitive  │       ├── ★ 4.3  A bathtub, a hurricane, the Gulf Stream: who feels the spin?  [three sizes]
L3  ○ noun                    │       └──   4.4  Squash a column of water and it turns: potential vorticity  ⚒  [seamount]
                              ├── IV · The air (6): what does a pressure tell you?
L2    noun                    │   ├── 5  Dry air
L3  ○ verb         primitive  │   │   ├── ★ 5.1  How high is this pressure? From the gas law to a height  [Everest]
L3  ○ adjective    primitive  │   │   ├── ★ 5.2  Cold, or just high up? Potential temperature, and air that stays put  [Alps]
L3  ○ noun         primitive  │   │   └──   5.3  Wind from, wind to, wind up: directions, and rising air in pascals  [Valencia]
L2    adjective               │   ├── 6  Moist air
L3  ○ noun         primitive  │   │   ├── ★ 6.1  How much water can air hold?  [Mediterranean autumn]
L3  ○ noun         primitive  │   │   └──   6.2  Why the wind off the mountain is warm and dry  [Alps]
L2    noun phrase             │   └── 7  A column of air
L3  ○ noun phrase  primitive  │       └── ★ 7.1  Less air above a plateau: columns, mole fractions, and which one to compare  [Altiplano]
                              ├── V · The sea (3): what sinks?
L2    noun                    │   └── 8  Heavy water
L3  ○ noun         structure  │       ├── ★ 8.1  Warm but salty, and still it sinks  [Mediterranean outflow]
L3  ○ adjective    primitive  │       ├── ★ 8.2  Gravity, turned down: two layers and slow hidden waves  [Strait of Gibraltar]
L3  ○ adverb                  │       └──   8.3  Where the straight line fails: cold and deep water  ⚒  [Weddell Sea]
                              ├── VI · Where they meet (5): what crosses the surface?
L2    noun                    │   ├── 9  Sun and Moon
L3  ○ noun                    │   │   ├──   9.1  The pole beats the equator, for a few weeks: daily sunlight  ⚒  [Arctic summer]
L3  ○ noun                    │   │   └──   9.2  The tide with no coasts: the Moon's and the Sun's pull  ⚒  [open ocean]
L2    noun                    │   └── 10 The last few metres
L3  ○ noun                    │       ├──   10.1 Wind near the ground, by day and by night  ⚒  [open plain]
L3  ○ noun                    │       ├──   10.2 The satellite sees the skin, the model holds the bulk  ⚒  [Mediterranean]
L3  ○ verb                    │       └──   10.3 From gas in the water to gas in the air  ⚒  [methane seep]
                              └── VII · Put it to work (4): does it hold up in real code?
L2    adverb                      ├── 11 One formula, any array
L3  ○ adverb       primitive      │   ├──   11.1 One number, a map, a GPU: the same function everywhere  [Mediterranean]
L3  ○ verb         primitive      │   └── ★ 11.2 How wrong could it be? Gradients, error bars, and the points where they break  [weather balloon]
L1    sentence                    └── 12 Capstones
L1  ○ sentence     primitive          ├── ★ 12.1 Read one weather balloon from the ground up  [Valencia]
L1  ○ sentence     structure          └──   12.2 Same formulas, another planet: change the record, not the code  [Mars]
```

(poe-places)=
## The places

Every example is a real place or a real thing, because a formula is easier to doubt when you can look the answer up.

| Place | What you would see | Why it is here |
| --- | --- | --- |
| The world | a planet with a thin skin of air | the answer is known, so a guess can be checked |
| Chimborazo and Everest | two summits, one near the equator | the taller one is not the farther one from the Earth's centre |
| Iberia, Svalbard and Greenland | the same map at two latitudes | a degree and a pixel shrink towards the pole |
| North Atlantic | an ocean several thousand kilometres wide | far enough for a flat map and a round ball to go wrong |
| Baltic Sea | buoys that draw loops after a storm | the clock of the Earth's rotation, seen in the water |
| Alps | cold summits, and warm wind in the valleys behind them | dry and moist air behave differently on the way up |
| Valencia | a coast with a weather balloon and heavy autumn rain | wind, moisture and a whole sky |
| Altiplano | a plateau with much less air above it | a column and a mole fraction tell different stories |
| Mediterranean outflow, Strait of Gibraltar | warm, salty water that slides under the Atlantic | heat and salt pull the density in opposite ways |
| Weddell Sea | some of the coldest sea water there is | the straight-line density fails |
| Arctic summer, open ocean | sun at midnight, and the tide without a coast | the planet's place next to the Sun and the Moon |
| Open plain, methane seep | wind over grass, bubbles in shallow water | what crosses the last few metres |
| Mars | thin, cold air of carbon dioxide | the same formulas with other records |

(poe-symbols)=
## The symbols

These keep one meaning through the whole series. Each one is a number at a place, or an array with one number for each place. All units are SI.

| Symbol | What it is |
| --- | --- |
| $\lambda$, $\varphi$, $h$ | longitude and latitude in degrees, and height above the ellipsoid in m |
| $z$ | height above the ground or the sea, in m |
| $a$, $f_e$, $e$ | the radius of the Earth at the equator in m, its flattening, and its eccentricity, with $e^2 = f_e (2 - f_e)$ |
| $R_1$ | the mean radius of the Earth, 6,371,008.8 m |
| $\Omega$ | how fast the Earth turns, in s⁻¹ |
| $f$, $\beta$ | the Coriolis parameter in s⁻¹, and how it grows to the north in m⁻¹ s⁻¹ |
| $g_0$ | standard gravity, 9.80665 m s⁻² |
| $p$, $T$, $\rho$ | pressure in Pa, temperature in K (in °C for sea water) and density in kg m⁻³ |
| $R_d$, $c_p$ | the gas constant and the heat capacity of dry air, in J kg⁻¹ K⁻¹ |
| $M$ | a molar mass, in kg mol⁻¹, with a subscript for the gas |
| $q$, $e_v$ | specific humidity in kg kg⁻¹, and vapour pressure in Pa |
| $S$ | the salinity of sea water |

A subscript 0 marks a reference value, and a subscript $s$ the surface.

(poe-course)=
## The series

**What it is.** Part I does one estimate from start to finish and then asks where its numbers come from. Part II measures the body we stand on, and Part III sets it turning. Parts IV and V fill it with air and sea. Part VI looks at the thin layers where the two meet, and at the light and the tide that arrive from outside. Part VII asks how sure we can be, and then puts everything into one weather balloon and onto another planet.

**The essence.** A formula is only as good as what it left out, so learn both together.

**Objectives.** By the end of the series you can:

- estimate a size before you compute it, and check it afterwards;
- say which constants and which Earth a number depends on;
- turn pressures into heights, columns and densities, in air with and without water;
- say when rotation, moisture or pressure may be ignored;
- put an error bar on a formula with its gradient.

(poe-part-1)=
## Part I · Before the physics

*Which numbers do we agree on?*

**What it is.** Before any physics there are numbers to agree on. This part makes one estimate with three of them, checks it, and then changes the numbers to see what moves.

**The essence.** Know roughly what the answer is before you compute it.

**Objectives.** By the end of the part you can:

- estimate a quantity from its units and a few known numbers;
- say which constants an answer depends on.

(poe-ch1)=
### 1 · Guess, then check

**Level 1 · sentence.** The whole method on one question: how heavy is the air?

**ELI5.** You want to know how heavy all the air on Earth is, and you can't put it on a scale. But the air presses on the ground, and you know how hard, because a barometer tells you. If you know how hard it presses on one square metre, and how many square metres there are, you can work it out in one line. Then somebody else does the same sum and gets a slightly different answer. Neither made a mistake: they started from slightly different numbers.

**What it is.** The first notebook goes through the whole method once: a guess, a formula, the numbers, and an answer you can look up. The second repeats it with other numbers. It shows that a constant is a choice that has to be written down, and how geophysix keeps each set of choices together in one record.

**The essence.** Most disagreements between two correct programs are disagreements about constants.

**Objectives.** By the end of the chapter you can:

- weigh the atmosphere from a pressure, a gravity and a radius;
- find out which constant makes two answers differ;
- build a record of your own and pass it to a formula.

**Symbols.** $p_s$ is the pressure at the ground, $A$ the area of the planet and $m_\mathrm{atm}$ the mass of its air, in kg. $k_B$ is the Boltzmann constant and $N_A$ the Avogadro constant. $M_d$ is the molar mass of dry air.

**Key equations**

- The weight above one square metre: $p_s / g_0$, in kg m⁻²
- The whole of it: $m_\mathrm{atm} = p_s A / g_0$, with $A = 4 \pi R_1^2$ on a ball
- A derived constant: $R_d = k_B N_A / M_d$, so it can't disagree with its parts

**Under the hood.** `STANDARD` is the default record, and [`Constants`](xref:api#geophysix.constants.Constants) builds another. Values that follow from others, such as $R_d$, are worked out and never stored. `WGS84`, `GRS80` and `SPHERE` are the bodies to choose from. [`cell_area`](xref:api#geophysix.earth.cell_area) gives the area of the whole planet as one cell.

**Read more.** The physics course: [units and dimensions](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch1).

**Where it breaks.** The standard pressure of 101,325 Pa puts 10,332 kg of air over every square metre, or 5.27 × 10¹⁸ kg over the planet. That is too much, because the standard pressure belongs to sea level, and a good part of the ground stands well above it. The formula is right and the number put into it is wrong.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | Weigh the atmosphere with three numbers | sentence | `STANDARD` (structure) | world | a pressure as a weight, kilograms on a square metre, an answer to compare with | new |
| 1.2 ★ | Same formula, two answers: whose gravity, whose radius? | adverb | `Constants` (structure) | world | records of constants, derived values, a record of your own | new |

(poe-part-2)=
## Part II · The shape

*Where am I, and how big is this?*

**What it is.** The Earth is a ball that bulges at the equator. This part says where a place is on it, how long a degree is, how far two places are apart and how big a pixel is.

**The essence.** Latitude and longitude are angles, so they need a body before they become metres.

**Objectives.** By the end of the part you can:

- turn a latitude, a longitude and a height into a position, and back;
- measure lengths, distances and areas on the ellipsoid and on a ball.

(poe-ch2)=
### 2 · Not quite a ball

**Level 2 · noun.** The body that every place sits on.

**ELI5.** Somebody asks which mountain sticks out farthest into space. You would say Everest, because it is the tallest. But the Earth is a bit fat around the middle, so a mountain near the equator starts from a higher place. A volcano in Ecuador wins, although it is much lower. Height is measured from the ground up, and the ground itself isn't equally far from the centre.

**What it is.** The first notebook places two summits in x, y and z, measured from the centre of the Earth, and compares them. The second asks how long a degree is. A degree to the north hardly changes, while a degree to the east shrinks to nothing at the pole.

**The essence.** A height and a latitude mean nothing until you say which ellipsoid they are measured from.

**Objectives.** By the end of the chapter you can:

- turn latitude, longitude and height into x, y and z, and back;
- say what the latitude on a map measures;
- give the length of a degree north and a degree east anywhere.

**Symbols.** $X$, $Y$ and $Z$ are a position from the centre of the Earth, in m, with $Z$ along the axis. $N(\varphi)$ and $M_\varphi(\varphi)$ are the two radii of curvature, in m: east to west, and north to south.

**Key equations**

- Two radii: $N = a / \sqrt{1 - e^2 \sin^2 \varphi}$ and $M_\varphi = a (1 - e^2) / (1 - e^2 \sin^2 \varphi)^{3/2}$
- Distance from the axis: $\sqrt{X^2 + Y^2} = (N + h) \cos \varphi$
- Along the axis: $Z = (N (1 - e^2) + h) \sin \varphi$
- One degree: $M_\varphi \pi / 180$ to the north, and $N \cos \varphi \pi / 180$ to the east

**Under the hood.** [`geodetic_to_ecef`](xref:api#geophysix.earth.geodetic_to_ecef) and [`ecef_to_geodetic`](xref:api#geophysix.earth.ecef_to_geodetic) go there and back. [`prime_vertical_radius`](xref:api#geophysix.earth.prime_vertical_radius) and [`meridional_radius`](xref:api#geophysix.earth.meridional_radius) are the two radii, and [`meridian_degree_length`](xref:api#geophysix.earth.meridian_degree_length) and [`parallel_degree_length`](xref:api#geophysix.earth.parallel_degree_length) the two degrees. All of them take the body as `earth=`.

**Read more.** geophysix: [the Earth's figure](xref:api#geophysix.earth.Ellipsoid). The physics course: [gravity and the geoid](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch26).

**Where it breaks.** The latitude on a map is the angle of the vertical, and not the angle seen from the centre of the Earth. At 45° the two differ by 0.19°, so mixing them up moves a place by 21 km. The summits have a smaller trap. Maps give heights above the sea, and the formula wants heights above the ellipsoid. Everest is 2,586 m taller than Chimborazo and still ends up 2.1 km closer to the centre, so here the slip doesn't change the winner.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Which summit is farthest from the Earth's centre? Latitude, height, x-y-z | noun | `geodetic_to_ecef` (primitive) | Chimborazo | the ellipsoid, geodetic latitude, height above the ellipsoid, there and back | new |
| 2.2 ★ | How long is a degree? | noun | `meridian_degree_length` (primitive) | Iberia, Svalbard | radii of curvature, a degree north and a degree east | new |

(poe-ch3)=
### 3 · Distance and area

**Level 2 · verb.** Measure on it.

**ELI5.** Look at a flight from Lisbon to New York on a flat map. The plane seems to take a silly detour to the north. It doesn't: pull a string tight on a globe between the two cities and it follows the plane. The flat map lies about pixels too. Near the pole they look just as big as at the equator, but they cover much less ground, so if you count them all the same, the ice counts too much.

**What it is.** The first notebook measures the shortest way across the North Atlantic and the direction you set off in, and then asks what the ball got wrong. The second gives every pixel of a map its own area and takes a mean over Greenland with and without it.

**The essence.** On a round planet, never measure in degrees and never average without areas.

**Objectives.** By the end of the chapter you can:

- work out a great-circle distance and the first bearing;
- say how wrong a ball is, and in which direction;
- weight a mean by the area of its cells.

**Symbols.** $d$ is a distance in m and $\sigma$ the angle between two places seen from the centre, in radians. A second place has the subscript 2, and $\Delta \lambda$ is the difference in longitude. $A_{ij}$ is the area of the cell in row $i$ and column $j$ of a map, in m², and $\phi_{ij}$ any value on the map.

**Key equations**

- Along a ball: $d = R_1 \sigma$, with $\cos \sigma = \sin \varphi_1 \sin \varphi_2 + \cos \varphi_1 \cos \varphi_2 \cos \Delta \lambda$
- A cell on a ball: $A_{ij} = R_1^2 \Delta \lambda_j (\sin \varphi_{i+1} - \sin \varphi_i)$, with $\Delta \lambda_j$ in radians
- A mean over a map: $\bar{\phi} = \sum_{ij} A_{ij} \phi_{ij} / \sum_{ij} A_{ij}$

**Under the hood.** [`great_circle_distance`](xref:api#geophysix.earth.great_circle_distance) uses a form that stays accurate for places that are very close or on opposite sides of the planet, where the cosine above loses its digits. It takes a ball only. [`initial_azimuth`](xref:api#geophysix.earth.initial_azimuth) gives the first bearing. [`cell_area`](xref:api#geophysix.earth.cell_area) is exact on the ellipsoid, and takes the edges of the cells.

**Read more.** [Add it up](https://jejjohnson.github.io/integrix/tutorials/) takes means over the planet further. Distances on the ellipsoid itself are an [open question](https://github.com/jejjohnson/geophysix/issues/20).

**Where it breaks.** From the pole to the equator is 10,002 km on the ellipsoid and 10,008 km on the ball, which is close enough for most work. Forgetting the areas is far worse. A cell of one degree by one degree covers 12,308 km² at the equator and 3,121 km² at 75° north, so next to the equator, a plain mean counts northern Greenland about four times too much.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 | The shortest way across an ocean, and what calling it a ball costs | verb | `great_circle_distance` (primitive) | North Atlantic | great circles, initial bearing, the error of a sphere | new |
| 3.2 ★ | How big is a pixel? Cell areas from equator to pole | verb | `cell_area` (primitive) | Greenland | cell areas on the ellipsoid, weighted means | new |

(poe-part-3)=
## Part III · The spin

*When does turning matter?*

**What it is.** The planet turns once a day, and everything that moves on it for long enough notices. This part gives the turning a number, says how that number changes with latitude, and shows who may ignore it.

**The essence.** Rotation matters when a motion lasts about as long as a day.

**Objectives.** By the end of the part you can:

- work out the Coriolis parameter and its gradient at any latitude;
- tell from a size and a speed whether the turning matters.

(poe-ch4)=
### 4 · A turning planet

**Level 2 · adjective.** The planet turns, and that decides which motions feel it.

**ELI5.** Try to roll a ball straight across a merry-go-round. It curves, and not because someone pushed it, but because the floor turned under it. The Earth is a very slow merry-go-round. A bath empties in a minute, and the Earth has hardly turned, so it doesn't care. A current that takes days to cross an ocean cares a lot, and so does a buoy that was pushed by a storm and then left alone: it draws loops.

**What it is.** The first notebook follows a buoy in the Baltic Sea and finds the number that sets the time of its loops. The second replaces the round Earth by a flat sheet whose turning changes steadily to the north, and asks how big the sheet may be. The third compares a bathtub, a hurricane and the Gulf Stream with one number. The fourth squashes a column of water over a seamount and sees it start to spin.

**The essence.** What counts is not how fast the Earth turns, but how long you give it.

**Objectives.** By the end of the chapter you can:

- work out $f$ at any latitude, and the time of an inertial loop;
- choose between one $f$, a β-plane and the full formula;
- use the Rossby number to say whether rotation matters;
- say why a column of water spins when its depth changes.

**Symbols.** $U$ and $L$ are the typical speed and size of a motion, in m s⁻¹ and m, and $\mathrm{Ro}$ is the Rossby number. $y$ is the distance to the north, in m. $\omega$ is how fast the water spins relative to the Earth, in s⁻¹, $H$ is the depth of a column in m, and $\Pi$ is its potential vorticity.

**Key equations**

- The turning at a latitude: $f = 2 \Omega \sin \varphi$
- The time of one loop: $2 \pi / \vert f \vert$
- The flat sheet: $f \approx f_0 + \beta (y - y_0)$, with $\beta = 2 \Omega \cos \varphi / M_\varphi$
- Who feels it: $\mathrm{Ro} = U / (\vert f \vert L)$, and rotation wins when it is well below 1
- A column keeps $\Pi = (\omega + f) / H$ while nothing rubs or mixes it

**Under the hood.** [`coriolis`](xref:api#geophysix.rotation.coriolis), [`beta`](xref:api#geophysix.rotation.beta) and [`beta_plane`](xref:api#geophysix.rotation.beta_plane). The Rossby number is one division, so the notebook writes it. Notebook 4.4 waits for `potential_vorticity`.

**Read more.** The physics course: [rotation](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch7). [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/) sets the same water moving.

**Where it breaks.** Start a flat sheet at 45° and walk north. After 5° its $f$ is 0.4 % too big, after 10° it is 1.4 %, after 20° it is 5 %, and after 30° it is 12 %. So a sheet is fine for a sea and poor for an ocean. The Rossby number has its own trap: a hurricane with 50 m/s at 50 km from its eye has a value of 16 at 25° north, so near the eye the wind doesn't follow the simple balance that works for the Gulf Stream, where it is about 0.2.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | Why drifters loop: the Coriolis parameter and its clock | noun | `coriolis` (primitive) | Baltic Sea | the Coriolis parameter, inertial circles and their period | new |
| 4.2 | Pretend it's flat: the β-plane, and how far it holds | adverb | `beta_plane` (primitive) | North Atlantic | $f_0$, $\beta$, the error against distance | new |
| 4.3 ★ | A bathtub, a hurricane, the Gulf Stream: who feels the spin? | adjective | `coriolis` (primitive) | three sizes | the Rossby number, geostrophic flow | new |
| 4.4 | Squash a column of water and it turns: potential vorticity | noun | — | seamount | potential vorticity, stretching and squashing | new ⚒ |

(poe-part-4)=
## Part IV · The air

*What does a pressure tell you?*

**What it is.** The air is a gas that has to carry its own weight. This part starts with dry air, adds water, and then adds up everything above one place.

**The essence.** Pressure is the weight of the air above, and nearly everything else in this part follows from that.

**Objectives.** By the end of the part you can:

- go from pressure to height and to density;
- say whether air will rise, sink or stay;
- say how much water air holds, and what happens when it lets go;
- turn a column of gas into a fraction of the air, and back.

(poe-ch5)=
### 5 · Dry air

**Level 2 · noun.** The air, with no water in it.

**ELI5.** Air has weight, so the air at the bottom is squeezed by all the air on top. Climb a mountain and there is less above you, so the pressure drops, and you can use a barometer to tell how high you are. It is also colder up there. But if you carried that cold air down to the beach, it would be squeezed and it would warm up. So to compare two lots of air fairly, bring them to the same place first.

**What it is.** The first notebook goes from the gas law to the height of a pressure level, and climbs Everest with it. The second brings air down to a common pressure, and uses the result to say whether the air over the Alps wants to turn over. The third is about words: a wind *from* the west, a current *to* the west, and rising air that a weather model reports in pascals a second with a minus sign.

**The essence.** Compare air at the same pressure, not at the same temperature.

**Objectives.** By the end of the chapter you can:

- turn a column of pressures and temperatures into heights;
- work out the potential temperature and read stability from it;
- change between components, speed and bearing in both conventions;
- turn a pressure velocity into metres a second.

**Symbols.** $\bar{T}$ is the mean temperature of a layer in K, and $\Delta z$ its thickness in m, between the pressures $p_1$ below and $p_2$ above. $\theta$ is the potential temperature in K, and $p_0$ is 100,000 Pa. $w$ is the upward speed in m s⁻¹ and $\omega_p$ the pressure velocity in Pa s⁻¹.

**Key equations**

- The gas law: $\rho = p / (R_d T)$
- Air carries its own weight: $\partial p / \partial z = -\rho g_0$
- So a layer is as thick as it is warm: $\Delta z = (R_d \bar{T} / g_0) \ln (p_1 / p_2)$
- Brought down to $p_0$: $\theta = T (p_0 / p)^{R_d / c_p}$, and the air is stable when $\partial \theta / \partial z > 0$
- Up is minus: $\omega_p = -\rho g_0 w$

**Under the hood.** [`hypsometric_height`](xref:api#geophysix.thermo.hypsometric_height) adds up the layers of [`hypsometric_thickness`](xref:api#geophysix.thermo.hypsometric_thickness). [`potential_temperature`](xref:api#geophysix.thermo.potential_temperature) and [`exner`](xref:api#geophysix.thermo.exner) hold the third idea, and [`dry_air_density`](xref:api#geophysix.thermo.dry_air_density) the gas law. [`wind_components`](xref:api#geophysix.wind.wind_components), [`wind_direction`](xref:api#geophysix.wind.wind_direction) and [`wind_speed`](xref:api#geophysix.wind.wind_speed) take a `convention`, and [`pressure_velocity`](xref:api#geophysix.thermo.pressure_velocity) and [`vertical_velocity`](xref:api#geophysix.thermo.vertical_velocity) go both ways.

**Read more.** The physics course: [stratification](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch8) and [the laws of thermodynamics](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch12).

**Where it breaks.** The height needs the temperature on the way up, and not only at the ground. With 15 °C all the way, the level of 500 hPa sits at 5,957 m. With air that cools to −21 °C up there, it sits at 5,584 m, so the shortcut is 370 m too high. The sign of the wind is the other trap: a wind of 10 m/s towards the east has a bearing of 270° in one convention and 90° in the other.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | How high is this pressure? From the gas law to a height | verb | `hypsometric_height` (primitive) | Everest | the gas law, hydrostatic balance, layer thickness, scale height | new |
| 5.2 ★ | Cold, or just high up? Potential temperature, and air that stays put | adjective | `potential_temperature` (primitive) | Alps | the Exner function, stable and unstable air | new |
| 5.3 | Wind from, wind to, wind up: directions, and rising air in pascals | noun | `wind_components` (primitive) | Valencia | bearings, two conventions, vertical and pressure velocity | new |

(poe-ch6)=
### 6 · Moist air

**Level 2 · adjective.** The same air with water in it, which carries heat.

**ELI5.** Warm air can hold more water than cold air, a lot more. When air is pushed up a mountain it cools, and at some height it can't hold its water, so a cloud forms and it rains. Making rain out of vapour releases heat, so the air on top is less cold than it should be. Then it falls down the other side, dry now, and warms up all the way. In the valley people open the window and it feels like spring.

**What it is.** The first notebook asks how much water the air over a warm autumn sea can hold, and compares it with what it does hold. The second takes air over the Alps, up one side and down the other, and finds the one temperature that stays the same on the way.

**The essence.** Water carries heat inside it, and gives it back when it turns into a cloud.

**Objectives.** By the end of the chapter you can:

- work out the most vapour that air can hold, and its relative humidity;
- say why moist air is lighter than dry air;
- follow air over a mountain, and say how warm it lands.

**Symbols.** $e_\mathrm{sat}$ is the vapour pressure of air that is full, in Pa, and $\mathrm{RH}$ the relative humidity. $T_c$ is the temperature in °C. $\epsilon = M_w / M_d$ is 0.622, the molar mass of water over that of dry air. $T_v$ is the virtual temperature in K. $\theta_e$ is the equivalent potential temperature in K.

**Key equations**

- Full air: $e_\mathrm{sat} = 611.2 \exp (17.67 T_c / (T_c + 243.5))$, a fit to measurements
- How full: $\mathrm{RH} = e_v / e_\mathrm{sat}$, with $e_v = q p / (\epsilon + (1 - \epsilon) q)$
- Lighter when moist: $T_v = T (1 + (1 / \epsilon - 1) q)$, to use in the gas law in place of $T$
- All the heat let go: $\theta_e$ is the $\theta$ that air reaches once all its water has rained out

**Under the hood.** [`saturation_vapour_pressure`](xref:api#geophysix.thermo.saturation_vapour_pressure), [`vapour_pressure`](xref:api#geophysix.thermo.vapour_pressure), [`relative_humidity`](xref:api#geophysix.thermo.relative_humidity), [`virtual_temperature`](xref:api#geophysix.thermo.virtual_temperature) and [`equivalent_potential_temperature`](xref:api#geophysix.thermo.equivalent_potential_temperature). The two fits are Bolton's (1980), and their docstrings give the equations.

**Read more.** The physics course: [moist thermodynamics](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch13).

**Where it breaks.** The first formula is a fit, good to 0.3 % between −35 and 35 °C, and it is for liquid water. Over ice the air holds less: at −10 °C the true value is 9 % lower, so a frosty morning looks drier than it is. And $\theta_e$ stays the same only if the air doesn't mix, while real air over a mountain does.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | How much water can air hold? | noun | `saturation_vapour_pressure` (primitive) | Mediterranean autumn | vapour pressure, relative humidity, virtual temperature | new |
| 6.2 | Why the wind off the mountain is warm and dry | noun | `equivalent_potential_temperature` (primitive) | Alps | condensation, equivalent potential temperature, the foehn | new |

(poe-ch7)=
### 7 · A column of air

**Level 2 · noun phrase.** All the air above one place, held in one number.

**ELI5.** Imagine a drinking straw from the ground to space, and count every molecule in it. On a high plateau the straw is shorter at the bottom, where the air is thickest, so you count far fewer. If you also count the methane, there is less of that too. Does the plateau have cleaner air? No. Of every million molecules, just as many are methane. So divide by all the air in the straw before you compare two places.

**What it is.** The notebook weighs the air above the Altiplano with a barometer, counts the methane in it, and compares it with the coast. It does so twice: as an amount on a square metre, and as a fraction of the dry air.

**The essence.** A satellite measures an amount, and a comparison needs a fraction.

**Objectives.** By the end of the chapter you can:

- go from a surface pressure to a column of dry air;
- change a column between mol m⁻², kg m⁻², molecules m⁻² and ppm·m;
- turn a column of a gas into a dry-air mole fraction, and back.

**Symbols.** $n_\mathrm{dry}$ is the column of dry air and $\Omega_\mathrm{gas}$ the column of a gas, both in mol m⁻². $W$ is the water in the column, in kg m⁻². $x$ is the dry-air mole fraction, without a unit.

**Key equations**

- The dry air above a place: $n_\mathrm{dry} = (p_s / g_0 - W) / M_d$
- A gas in it: $\Omega_\mathrm{gas} = x n_\mathrm{dry}$
- In kilograms: $\Omega_\mathrm{gas} M_\mathrm{gas}$

**Under the hood.** [`dry_air_column`](xref:api#geophysix.columns.dry_air_column), [`column_from_mixing_ratio`](xref:api#geophysix.columns.column_from_mixing_ratio) and [`mixing_ratio_from_column`](xref:api#geophysix.columns.mixing_ratio_from_column), with [`convert`](xref:api#geophysix.columns.convert) for the units and `CH4` for the molar mass.

**Read more.** [Follow the methane](https://jejjohnson.github.io/plumax/tutorials/) starts from these units and finds a leak.

**Where it breaks.** With 1,900 ppb of methane everywhere, there is 0.68 mol m⁻² of it above a place at 1,013 hPa and 0.42 above one at 625 hPa. On a map of columns the plateau looks 38 % cleaner, although its air is the same. The water matters as well. Forget 50 kg m⁻² of it and the dry air comes out 0.5 % too high, which makes the methane look about 9 ppb too low.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Less air above a plateau: columns, mole fractions, and which one to compare | noun phrase | `dry_air_column` (primitive) | Altiplano | the dry-air column, column units, dry-air mole fraction | new |

(poe-part-5)=
## Part V · The sea

*What sinks?*

**What it is.** Sea water hardly changes its density, and yet that small change moves the deep ocean. This part says what makes water heavy, and what a small difference in weight can do.

**The essence.** The sea is moved by differences of a few parts in a thousand.

**Objectives.** By the end of the part you can:

- work out density from temperature and salinity;
- work out the gravity that a layer inside the sea feels;
- say when a straight-line density is not enough.

(poe-ch8)=
### 8 · Heavy water

**Level 2 · noun.** The sea, and what makes it sink.

**ELI5.** Warm water floats on cold water, as you know from a swimming lake. Salt does the opposite: it makes water heavier. The Mediterranean is warm, but the sun has dried it out and left the salt behind. So when its water flows out into the Atlantic it is warm and still sinks, and slides down the slope like syrup. Between it and the water above, slow waves run that nobody on the surface can see.

**What it is.** The first notebook adds up what heat and salt do to the weight of Mediterranean water. The second puts it under the Atlantic at Gibraltar and works out how weak gravity feels between the two, and how slowly their waves run. The third goes to the Weddell Sea, where the simple formula gives the wrong answer.

**The essence.** Inside the sea, gravity works on a difference in weight, so everything happens slowly.

**Objectives.** By the end of the chapter you can:

- work out density from temperature and salinity, and say which of them wins;
- work out the reduced gravity between two layers, and the speed of a wave between them;
- say when you need a curved equation of state.

**Symbols.** $\alpha$ is the thermal expansion in K⁻¹ and $\beta_S$ the haline contraction, for each unit of salinity. $\rho_0$, $T_0$ and $S_0$ are reference values. $\rho_1$ and $\rho_2$ are the densities of the upper and lower layer, and $H_1$ and $H_2$ their depths in m. $g'$ is the reduced gravity in m s⁻² and $c$ the speed of a long wave between the layers in m s⁻¹.

**Key equations**

- A straight line: $\rho = \rho_0 (1 - \alpha (T - T_0) + \beta_S (S - S_0))$
- Gravity between two layers: $g' = g_0 (\rho_2 - \rho_1) / \rho_0$
- A long wave between them: $c = \sqrt{g' H_1 H_2 / (H_1 + H_2)}$
- A curve, with pressure in it: $\rho = (p + P) / (\Lambda + \alpha_0 (p + P))$, where $P$, $\Lambda$ and $\alpha_0$ are polynomials in temperature and salinity (Wright, 1997)

**Under the hood.** [`LinearEOS`](xref:api#geophysix.seawater.LinearEOS) holds the five numbers of the straight line, and `LINEAR_EOS` is the default. [`linear_density`](xref:api#geophysix.seawater.linear_density), [`linear_density_anomaly`](xref:api#geophysix.seawater.linear_density_anomaly), [`buoyancy`](xref:api#geophysix.seawater.buoyancy) and [`reduced_gravity`](xref:api#geophysix.seawater.reduced_gravity) use it. Notebook 8.3 waits for the curved one.

**Read more.** The physics course: [stratification](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch8). [More than one number](https://jejjohnson.github.io/diagnostix/tutorials/) checks a model's density with the full standard.

**Where it breaks.** The straight line has one thermal expansion, 2 × 10⁻⁴ K⁻¹. Wright's curve gives 0.5 × 10⁻⁴ at 0 °C and 3.1 × 10⁻⁴ at 27 °C, so near freezing the line makes temperature count almost four times too much. It also has no pressure in it, so it can't be used to compare the bottom of the sea with the top.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | Warm but salty, and still it sinks | noun | `LinearEOS` (structure) | Mediterranean outflow | thermal expansion, haline contraction, the density anomaly | new |
| 8.2 ★ | Gravity, turned down: two layers and slow hidden waves | adjective | `reduced_gravity` (primitive) | Strait of Gibraltar | buoyancy, reduced gravity, internal waves | new |
| 8.3 | Where the straight line fails: cold and deep water | adverb | — | Weddell Sea | a curved equation of state, pressure, the speed of sound | new ⚒ |

(poe-part-6)=
## Part VI · Where they meet

*What crosses the surface?*

**What it is.** Light and a pull arrive from outside, and heat, wind and gas cross the surface. This part takes them one at a time. All five notebooks wait for code, so read it as a plan.

**The essence.** What crosses the surface is decided in layers far thinner than anything a model or a map can show.

**Objectives.** By the end of the part you can:

- work out how much sunlight a latitude gets on a day, and how high the tide would stand;
- turn a wind, a temperature or a concentration into a flux, and say what the formula assumes.

(poe-ch9)=
### 9 · Sun and Moon

**Level 2 · noun.** What reaches the planet from outside: light and a pull.

**ELI5.** At the North Pole in June the sun never sets. It stands low, but it shines for all 24 hours, and over a whole day the top of the air there gets more light than anywhere on the equator. The Moon does something quieter: it pulls on the sea. If there were no land and the sea could follow at once, the water would rise and fall by a few tens of centimetres at most. The great tides you see on a beach need a coast.

**What it is.** The first notebook works out how much sunlight each latitude gets on each day, from the tilt of the Earth and the length of the day. The second adds up ten slow waves of the Moon's and the Sun's pull, and gives the height of a sea that follows them without delay.

**The essence.** Both are pure geometry, so they are known for any day and any place.

**Objectives.** By the end of the chapter you can:

- work out the daily mean sunlight at the top of the air;
- work out the tide of a sea without coasts;
- say what each of them leaves out.

**Symbols.** $S_0$ is the solar constant in W m⁻², $\delta$ the latitude where the sun stands overhead and $H_0$ the hour angle of sunset, in radians. $r$ is the distance to the sun over its mean. For the tide, $\eta$ is the height in m. Each constituent $c$ has an amplitude $A_c$ in m, a frequency $\omega_c$ in s⁻¹, a number of bulges $m_c$, a shape $G_{m_c}$ in latitude, and a factor $\mathcal{L}_c$ for the solid Earth, which yields too.

**Key equations**

- Sunset: $\cos H_0 = -\tan \varphi \tan \delta$
- A day's mean of light: $Q = S_0 (H_0 \sin \varphi \sin \delta + \cos \varphi \cos \delta \sin H_0) / (\pi r^2)$
- A sea that follows at once: $\eta = \sum_c \mathcal{L}_c A_c G_{m_c}(\varphi) \cos (\omega_c t + m_c \lambda)$

**Under the hood.** Both functions are planned, as `daily_insolation` and the equilibrium tide. The issues hold the table of the ten constituents and the constants they need.

**Read more.** The issues: [sunlight](https://github.com/jejjohnson/geophysix/issues/84), [its constants](https://github.com/jejjohnson/geophysix/issues/83) and [the tide](https://github.com/jejjohnson/geophysix/issues/99). The physics course: [the Earth's energy balance](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch28).

**Where it breaks.** The largest constituent, the Moon's twice-daily tide, stands only 0.17 m high at the equator in this formula. A real bay can see metres, because water takes time to move and piles up against the land. So the formula is what pushes a tide model, and not a forecast for a harbour. The sunlight stops at the top of the air: clouds and ice decide how much of it stays.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 | The pole beats the equator, for a few weeks: daily sunlight | noun | — | Arctic summer | declination, the length of a day, daily mean sunlight | new ⚒ |
| 9.2 | The tide with no coasts: the Moon's and the Sun's pull | noun | — | open ocean | constituents, the equilibrium tide, a solid Earth that yields | new ⚒ |

(poe-ch10)=
### 10 · The last few metres

**Level 2 · noun.** The thin layers where air and sea touch.

**ELI5.** Hold your hand close to a table with a fan blowing over it. Right at the surface there is hardly any wind. Every surface has such a thin, lazy layer, and heat and gas have to squeeze through it. On the sea it is so thin that a satellite sees a slightly cooler skin than the water a ship measures. And a gas that bubbles up from the sea floor gets out faster when the wind stirs the top.

**What it is.** The first notebook asks how the wind grows with height over a plain, on a hot day and on a clear night. The second turns the temperature of the upper sea into the temperature that a satellite sees. The third turns methane in the water into methane in the air.

**The essence.** A flux is a difference times a speed, and the hard part is the speed.

**Objectives.** By the end of the chapter you can:

- go from a wind at 10 m to a friction velocity, by day and by night;
- estimate the difference between the skin and the water below it;
- turn a concentration and a wind into a flux of gas.

**Symbols.** $u_*$ is the friction velocity in m s⁻¹, $z_0$ the roughness length in m and $\kappa$ the von Kármán constant, 0.4. $L_O$ is the Obukhov length in m and $\psi_m$ a stability function. $T_\mathrm{skin}$ and $T_\delta$ are the temperatures above and below the cool skin, whose thickness is $\delta_s$ in m. $Q_s$ is the heat that goes through it into the sea, in W m⁻², and $\rho_w c_w k_w$ its conductivity. $k$ is the transfer velocity, $\mathrm{Sc}$ the Schmidt number, $C_w$ the gas in the water in mol m⁻³ and $S_g p$ what it would be in balance with the air.

**Key equations**

- Wind with height: $U(z) = (u_* / \kappa) (\ln (z / z_0) - \psi_m(z / L_O) + \psi_m(z_0 / L_O))$
- Across the skin: $T_\mathrm{skin} - T_\delta = \delta_s Q_s / (\rho_w c_w k_w)$, leaving out the little sunlight it absorbs
- Out of the sea: $F = k (C_w - S_g p)$, with $k = 0.251 \langle U_{10}^2 \rangle (\mathrm{Sc} / 660)^{-1/2}$ in cm h⁻¹ (Wanninkhof, 2014)

**Under the hood.** All three are planned: a `surface_layer` module, which moves over from plumax, the skin temperature, and the gas transfer. plumax has the first one today, for its plumes.

**Read more.** The issues: [surface layer](https://github.com/jejjohnson/geophysix/issues/80), [skin temperature](https://github.com/jejjohnson/geophysix/issues/98) and [gas exchange](https://github.com/jejjohnson/geophysix/issues/100). The physics course: [air–sea coupling](https://jejjohnson.github.io/geoknowledge/course-physics/#course-physics-ch29). [Follow the methane](https://jejjohnson.github.io/plumax/tutorials/) uses the wind profile.

**Where it breaks.** On a clear, calm night the first formula has no answer at all. With 2 m/s at 10 m over a surface with a roughness of 0.1 m, it stops when the ground takes more than 6.4 W m⁻² out of the air. The third formula wants the mean of the squared wind. Put in the square of the mean wind, with winds that vary as they usually do over a month, and the flux comes out 21 % too small.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 | Wind near the ground, by day and by night | noun | — | open plain | the log law, friction velocity, the Obukhov length | new ⚒ |
| 10.2 | The satellite sees the skin, the model holds the bulk | noun | — | Mediterranean | the cool skin, the warm layer | new ⚒ |
| 10.3 | From gas in the water to gas in the air | verb | — | methane seep | transfer velocity, the Schmidt number, squared winds | new ⚒ |

(poe-part-7)=
## Part VII · Put it to work

*Does it hold up in real code?*

**What it is.** The last part turns to the code and to real cases. It runs one formula on every kind of array, asks for its gradient, and then reads a weather balloon and another planet with what the series has built.

**The essence.** An answer without an error bar is half an answer.

**Objectives.** By the end of the part you can:

- run the same formula on NumPy, JAX and labelled arrays;
- carry an error through a formula;
- build a full reading of a place from formulas you can defend.

(poe-ch11)=
### 11 · One formula, any array

**Level 2 · adverb.** How a formula runs: on which arrays, and with what error.

**ELI5.** You have a recipe for one pancake. It would be silly to write a new recipe for a hundred, or for your friend's kitchen. A good formula in code is like that: one recipe for one number, for a whole map, and for a faster computer. And if someone asks how sure you are, wiggle each ingredient a little and see how much the pancake changes. That tells you which one to measure better.

**What it is.** The first notebook runs one formula on a number, on a labelled map, and on JAX arrays that are compiled and run in batches. The second asks for its gradient, uses it to carry the errors of a thermometer and a barometer into a height, and then goes looking for the places where a gradient breaks.

**The essence.** The gradient of a formula says which input deserves a better instrument.

**Objectives.** By the end of the chapter you can:

- run a formula on NumPy, xarray and JAX without changing it;
- say what single precision costs;
- turn errors on the inputs into an error on the answer;
- find the points where a formula has no gradient.

**Symbols.** $y = F(x_1, \ldots, x_n)$ is any formula with $n$ inputs. $\sigma_i$ is the standard deviation of the error on $x_i$, and $\sigma_y$ that of the answer. The errors are small and independent.

**Key equations**

- From inputs to answer: $\sigma_y^2 = \sum_i (\partial F / \partial x_i)^2 \sigma_i^2$
- Which one matters: the share of input $i$ is $(\partial F / \partial x_i)^2 \sigma_i^2 / \sigma_y^2$

**Under the hood.** Every function follows the array API standard, so the arrays you pass in decide where it runs. An xarray `DataArray` comes back as one, and dimensions are matched by name. `jax.grad`, `jax.jit` and `jax.vmap` work from the outside.

**Read more.** geophysix: [the API](xref:api#geophysix). JAX: [automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html).

**Where it breaks.** A position from the centre of the Earth is a number of about 6.4 million metres, and in single precision such numbers are 0.5 m apart. So a height taken from them is no better than that. Gradients have holes too: the bearing from a place to itself has no direction, and [its gradient is not a number today](https://github.com/jejjohnson/geophysix/issues/64), which then spoils the gradient of a whole batch.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 | One number, a map, a GPU: the same function everywhere | adverb | `potential_temperature` (primitive) | Mediterranean | the array API, labelled arrays, `jit` and `vmap`, single precision | new |
| 11.2 ★ | How wrong could it be? Gradients, error bars, and the points where they break | verb | `hypsometric_height` (primitive) | weather balloon | `jax.grad`, propagation of error, singular points | new |

(poe-ch12)=
### 12 · Capstones

**Level 1 · sentence.** The whole method, on a real sky and on another planet.

**ELI5.** Let go of a weather balloon and it tells you the pressure, the temperature, the moisture and the wind, all the way up. From that you can say how high it is, where the clouds should be, and whether the afternoon will bring a storm. That is everything you have learned, in one go. Now do it on Mars. You don't need new recipes, only new ingredients, and a little care with the recipes that were really about Earth.

**What it is.** The first notebook reads one weather balloon from Valencia: heights, stability, moisture, the wind and the water above the city, each with an error bar. The second takes the same functions to Mars by changing two records, and sorts the formulas into those that travel and those that don't.

**The essence.** A formula that carries its constants with it can go anywhere its assumptions go.

**Objectives.** By the end of the chapter you can:

- read a whole ascent with formulas you can defend;
- say which number in the reading is the least certain, and why;
- tell a law from a fit by trying it somewhere else.

**Symbols.** Nothing new. The chapter uses the symbols of chapters 2 to 7.

**Key equations**

- Heights and columns: the equations of [chapter 5](#poe-ch5) and [chapter 7](#poe-ch7)
- The height over which pressure falls by a factor $e$: $R_d T / g_0$, about 8.4 km for the Earth at 15 °C
- The errors: the equation of [chapter 11](#poe-ch11)

**Under the hood.** Most of `geophysix.thermo` and `geophysix.wind` for the balloon. For Mars, a new [`Constants`](xref:api#geophysix.constants.Constants) for gravity and the air, and [`sphere`](xref:api#geophysix.earth.sphere) for the size and the spin.

**Read more.** [From the map to the answer](https://jejjohnson.github.io/geotoolz/map-to-answer/) does the same for a whole region.

**Where it breaks.** The gas law, hydrostatic balance and the Coriolis parameter travel to Mars. The potential temperature needs a new reference pressure, because no place on Mars has 1,000 hPa. The fit for full air doesn't travel, because it was measured over liquid water. A record can hold new constants, but it can't say which formulas are still true.

| # | Tutorial | Role | You call | Place | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | Read one weather balloon from the ground up | sentence | `hypsometric_height` (primitive) | Valencia | heights, stability, moisture and wind of one ascent, with error bars | new |
| 12.2 | Same formulas, another planet: change the record, not the code | sentence | `Constants` (structure) | Mars | new records for the air and the body, which formulas still hold | new |

## What this page leaves out

These subjects are close to the Earth in formulas and are taught elsewhere, on purpose.

- **Taught in [Boxes, triangles and waves](https://jejjohnson.github.io/gridax/tutorials/):** gradients, divergence and everything else that needs a neighbour.
- **Taught in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/):** anything that moves in time, such as waves, currents and storms.
- **Taught in [From the map to the answer](https://jejjohnson.github.io/geotoolz/map-to-answer/):** the same formulas on real fields, with their units, gaps and file formats.
- **Taught in [Follow the methane](https://jejjohnson.github.io/plumax/tutorials/):** plumes, light and what a satellite measures.
- **Taught in the [physics course](https://jejjohnson.github.io/geoknowledge/course-physics/):** where the laws come from.
- **Not planned:** map projections, the geoid and models of gravity, and tides near a coast.

(poe-build-list)=
## What has to be built first

Seven notebooks carry a ⚒, and none of them is on the core path.

| For | What is missing | Issue |
| --- | --- | --- |
| 4.4 | potential vorticity at a point | [geophysix#52](https://github.com/jejjohnson/geophysix/issues/52) |
| 8.3 | an equation of state with curvature and pressure | [geophysix#97](https://github.com/jejjohnson/geophysix/issues/97); the full standard waits for [geophysix#34](https://github.com/jejjohnson/geophysix/issues/34) |
| 9.1 | the daily mean sunlight, and the solar constant | [geophysix#84](https://github.com/jejjohnson/geophysix/issues/84), [geophysix#83](https://github.com/jejjohnson/geophysix/issues/83) |
| 9.2 | the equilibrium tide of ten constituents | [geophysix#99](https://github.com/jejjohnson/geophysix/issues/99) |
| 10.1 | the surface layer: stability functions, friction velocity, Obukhov length | [geophysix#80](https://github.com/jejjohnson/geophysix/issues/80) |
| 10.2 | the cool skin and the warm layer | [geophysix#98](https://github.com/jejjohnson/geophysix/issues/98) |
| 10.3 | the gas transfer velocity and the flux | [geophysix#100](https://github.com/jejjohnson/geophysix/issues/100) |
