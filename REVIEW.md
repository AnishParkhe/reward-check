# Independent review

Each round was done by a fresh reviewer agent that had not seen the build. It got only the project folder, the idea and the article, ran the project from a clean copy, and returned findings. Every finding was either fixed (with evidence) or disputed (with a reason), and the next reviewer re-checked the fixes and ruled on the disputes.

## Round 1

- **R1** (blocker, core behaviour / keyframe coverage): fixed. walk.yaml now has 16 poses (added step_in_place, step_reversing, rushing, hop, rocking, shallow, back_legs_low, headstand, over_vertical) with orderings; tip_up and hold got more bad poses and good examples. tests/test_terms.py flips and removes every term of each stage's good example: all 50 breakages caught (pytest 169 passed). Article now says exactly that.
- **R2** (blocker, post accuracy: prompt): fixed. Article 'Where it runs' renamed 'Where it will run', describes Playground training as a plan; the 'Checking a reward' section now describes reward-check's real prompt (state field docs, one-sentence stage, the user's words, rules; LLM returns a whole reward function with named terms).
- **R3** (blocker, post accuracy / usefulness: path to training): disputed. Wording fixed everywhere (story.made, demo, 'Where it will run', 'Training the stages' in future tense; README says no training here and a passing reward is ported by hand). A Playground/JAX adapter is out of scope for this mini project: the article's subject is checking rewards before training, training is explicitly the next step, and building a JAX-traceable reward contract would turn a small checker into a training framework.
- **R4** (major, checker correctness): fixed. Margin = max(1e-6, 1% of spread of totals); near-ties reported as ties; hints only when a transform fixes all real inversions; tests for ties and the static-pose Sonnet false-hint case.
- **R5** (major, sandbox / LLM output handling): fixed. No key truncation; duplicates/over-200-char names are errors; tested.
- **R6** (major, usability: common LLM replies rejected): fixed. from math import x and import math as m accepted; extraction prefers block with def reward, handles bare/unclosed/multiple fences; clear message; tested.
- **R7** (major, error handling): fixed. Malformed/wrong model -> 'not the Menagerie Go1' exit 2; --timeout positive finite; SIGINT exit 130 (tested with real SIGINT); scheme added to URLs; --render suffix checked up front; tested.
- **R8** (major, missing features for the use case): fixed. --keyframes FILE with schema validation on score/run/poses/prompt; run --rounds N sends code+flags back, saves each attempt, stops when clean; tested with mock server (buggy then fixed).
- **R9** (major, OPTIMIZATION.md): fixed. scripts/measure.py added; OPTIMIZATION.md has commands, baseline commit 25e7085 (true pre-optimisation), machine details; percentages from unrounded bytes; 0.36 MB figure removed.
- **R10** (minor, optimisation depth): fixed. State cache keyed on keyframe bytes + go1.xml + version + state code: cached scoring imports neither mujoco nor numpy (-X importtime checked); fetch-model keeps only XML, needed meshes and licence (10.3 MB); docs PNG downscaled to 960 px and the two non-hero PNGs dropped; install footprint stated in README.
- **R11** (minor, visuals): fixed. New camera showing both front feet, sky cropped, velocity arrows (trunk green, swing foot pink), red border on the wrongly-high pose and amber on the pose it beat/ties, legend in image. Lead viewed the Haiku walk grid.
- **R12** (minor, output polish): fixed. -0.00 normalised, zero terms dropped from top terms, UNUSED collapsed to one line; tested.
- **R13** (minor, packaging): fixed. Packages declared; non-editable wheel builds without warning and contains the 3 YAML files.
- **R14** (minor, README / reproducibility): fixed. README has git clone/cd and prerequisites; article Try-it has the clone line; examples/llm/README states 'Claude Sonnet and Claude Haiku (Anthropic), via a coding agent's sub-agents on 2026-12-24; exact model versions not recorded'; tests/fixtures/walk_static.yaml + test reproduce 'both passed with static poses, swing/step 0'.

## Round 2

- **R15** (major, post accuracy: Sonnet result): fixed. Article paragraph rewritten: Sonnet never ranks a wrong pose above a right one but fails on two borderline ties (back_legs_low, handstand_rocking, within 1% of score spread); Haiku's backward step is the clear bug. demo and mini_project.demo front matter updated to match.
- **R16** (minor, post: companion text): fixed. Inline URL removed from the share post; it keeps 'Link in the comments'.
- **R17** (minor, reproducibility claim): fixed. examples/llm/walk_prompt.txt is the exact prompt sent (byte-identical to what 25e7085 generates); llm/README says the replies answer that saved prompt; article says the exact prompt is saved next to the replies.
- **R18** (minor, optimisation: less space / fewer resources): fixed. Depends on mujoco-core>=4.0,<5 on Python 3.11+ (mujoco>=3.3.3,<4 below); GL deps moved to [render]. Fresh-venv footprint base 126.9 MB -> 86.0 MB (-32%), with [render] 147.3 -> 115.9 MB; OPTIMIZATION.md and README updated; 180 tests pass in fresh venvs on 3.11-3.13.
- **R19** (minor, visuals): fixed. Arrows drawn in 2D over the render (no shadows), comment fixed, tiles show 'feet down' where it differs (hop: none); docs PNG regenerated.
- **R20** (minor, error messages): fixed. Unknown state field -> 'line N: s.pitch is not a state field; fields are: ...' (also sent by --rounds); tested.
- **R21** (minor, output / code polish): fixed. .3g formatting for |value| >= 1e6 in table, flags and image labels; ast.parse replaces compile flag; tested.
- Ruling on R3: accepted: the article, story fields and README now say plainly that nothing is trained here, that Playground training is a plan and that rewards are ported by hand. The tool's stated purpose, checking a reward before spending GPU time, holds without a JAX adapter.

## Round 3

- **R22** (minor, visuals: committed screenshot): fixed. docs PNG regenerated after the last code change; fresh render at HEAD is byte-identical (cmp), also from a fresh-venv install; README shows the exact command.
- **R23** (minor, visuals: render output): fixed. Arrows with projected length < 20 px are skipped (the text line gives the velocity); test added; hold grid checked.
- **R24** (minor, optimisation: faster (--render)): fixed. Thumbnails drop the shadow map and reflections (soft contact spots instead); 16-tile walk render 5.51 s -> 2.52 s wall, CPU 8.18 -> 3.01 s (median of 8 alternating runs vs 0b8d505); added to OPTIMIZATION.md 'Rendering' table and scripts/measure.py; grids viewed before/after.
- **R25** (minor, error messages): fixed. Unavailable builtins caught at validation: 'line N: `print` is not available; allowed: ...'; local shadowing still works; same error on every pose reads '(on all poses)'; tested.

## Round 4

- **R26** (minor, security: untrusted output in the terminal report): fixed. Non-printable characters escaped in term names, reward exception messages, RewardError and LLMError text; newline+ESC name prints on one line escaped; tests for name and exception message.
- **R27** (minor, README: install steps): fixed. README install block and the article's Try-it block now create and activate a venv before pip install.
- **R28** (minor, error messages: --render without the [render] extra): fixed. ImportError on --render now ends with "install the extra: pip install -e '.[render]'"; tested; confirmed in a fresh base-install venv.
- **R29** (minor, post: claims about the author's own history): fixed. Both sentences made general: 'Writing rewards by hand is slow, fiddly work' and 'the classic reward bugs fail exactly this test'.

## Round 5

- **R30** (major, post: false claim about the Sonnet result): fixed. Sentence now 'Sonnet's reward gets none of the listed orderings backwards, but it fails too.'; added that Haiku's reward has the same two ties; demo and mini_project.demo fields say 'the same two borderline ties in both' / 'two borderline ties both share'.
- **R31** (minor, post: description of the keyframe format): fixed. Now 'The stage file lists which poses should beat which.'

## Round 6

- **R32** (minor, error handling: LLM client): fixed. _post now maps http.client.HTTPException (incl. while reading an HTTP error body) to LLMError -> exit 2, no traceback; keyframe numbers too large for a float report 'must be a finite number'; tests for localhost:abc, an SSH-banner socket and the 400-zero pitch_deg (pytest 192 passed). OPTIMIZATION.md regenerated at HEAD.

## Round 7 (approved, no findings)

