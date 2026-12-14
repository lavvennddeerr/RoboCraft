# Scenario evaluation (synthetic)

Synthetic scenarios on generated signals; not a clinical sensitivity or specificity.

| Scenario | Group | Expected | Result | Seconds to first question | Outcomes | First question as expected | As first written (at most 1 question) |
|---|---|---|---|---|---|---|---|
| very_high_at_rest | danger | asked (28-46 s) | asked 3x | 30 | hospital_called; hospital_called; hospital_called | yes | NO |
| rapid_rise_at_rest | danger | asked (60-120 s) | asked 4x | 82 | hospital_called; hospital_called; hospital_called; hospital_called | yes | NO |
| weak_recovery_after_exercise | danger | asked (55-110 s) | asked 5x | 90 | hospital_called; hospital_called; hospital_called; hospital_called; hospital_called | yes | NO |
| very_low_direct_reading | danger | asked (28-46 s) | asked 3x | 30 | hospital_called; hospital_called; hospital_called | yes | NO |
| very_low_from_signal | danger | not asked | not asked |  | - | yes | yes |
| repeated_episodes | danger | asked (200-245 s) | asked 1x | 230 | hospital_called | yes | yes |
| no_answer_from_wearer | danger | asked (28-46 s) | asked 3x | 30 | hospital_called; hospital_called; hospital_called | yes | NO |
| slightly_high_at_rest | borderline | asked (140-175 s) | asked 1x | 120 | dismissed | NO | NO |
| high_in_exercise_within_limits | borderline | not asked | not asked |  | - | yes | yes |
| rest | normal | not asked | not asked |  | - | yes | yes |
| walking | normal | not asked | not asked |  | - | yes | yes |
| exercise | normal | not asked | not asked |  | - | yes | yes |
| single_spike | normal | not asked | not asked |  | - | yes | yes |
| weak_signal | normal | not asked | not asked |  | - | yes | yes |
