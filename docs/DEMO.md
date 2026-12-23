# The browser demo: how it is designed, and why

The page is in `web/`. This note says who it is for, what they should be able to do, and which choices follow from that.

## What the demo is for

Chhaya is a robot that people build at home. The demo lets them try it before they print anything. It answers three
questions:

1. **What is it?** A small humanoid that walks to where you point.
2. **Does it really balance?** You can push it and see.
3. **How does it do that?** One neural network reads its senses and moves 20 joints.

| Visitor | Has | Wants |
|---|---|---|
| Someone who follows a link, mostly on a phone | 30 seconds | to see it walk and to touch something |
| A maker who might build it | 5 minutes | its size, how well it walks, where the files are |
| An engineer or recruiter | 5 minutes | to see that it is computed live, and what goes in and out of the network |

## What was wrong with the first page

| Finding | Change |
|---|---|
| An empty white space gave no idea of size | a room with a window, a table and a 3D printer |
| The name means shadow, but the shadow was hardly visible | a low sun, so its shadow is long and moves with it |
| Nothing happened until you found the controls | it walks a few steps by itself, and one sentence says what to do |
| Many buttons and numbers were always on screen | four buttons; steering and senses open only when asked for |
| Pushing was a button far away from the robot | tap Chhaya itself; it is pushed away from you |
| Steps were hard to see: its feet lift only 2 to 6 mm | footprints on the floor, and a strip that shows which foot stands |
| After a fall you had to find the reset button | it gets a new start by itself, at the same place |

## Decisions

- **The floor is the control.** Tap where it should go. A ring marks the spot.
- **One status sentence** under the name says what Chhaya is doing now.
- **Push of 0.2 m/s.** Training used pushes of up to 0.3 m/s. At 0.2 it caught itself in 96 of 96 tries; at 0.3 it fell in up to 5 of 24.
- **Spots stay 85 cm away from the walls**, so it has room to stop.
- **Senses window:** how far it leans, how fast it goes, which foot stands, and what the network asks of each joint. These are
  the values the network works with, read from the running simulation.
- **Phones:** buttons are at the bottom, in reach of the thumb. An open window moves the picture up, so the legs stay visible.

## Checking it

`node test_sim.mjs .` in `web/` (see the README) compares the observations with the Python environment, and lets Chhaya walk
to four spots. After a change to the page, also look at it in a wide window and at phone size, and try: tap the floor, push,
follow, steer, open the senses window.
