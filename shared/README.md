# Watch -> backend message (contract between Huda and Samah)

One message = 8 seconds of readings. A new window starts every 2 seconds
when replaying PPG-DaLiA.

| key | type | notes |
|---|---|---|
| `source` | `"replay"` or `"synthetic"` | must be shown on screen |
| `timestamp` | text | ISO 8601 with time zone, e.g. `2026-12-05T16:30:00+03:00` |
| `ppg` | 512 numbers | 64 Hz |
| `acc_x`, `acc_y`, `acc_z` | 256 numbers each | 32 Hz, unit g |

Planned endpoint (Samah): `POST /windows`, body = this JSON.
Reply `200` if accepted, `422` with the error text if invalid.

```python
from data_processing.synthetic import make_window
from shared.sensor_window import SensorWindow

text = make_window(bpm=72, motion_g=0.01).to_json()  # watch side
window = SensorWindow.from_json(text)                # backend side, raises ValueError
```

Change this format only after both developers agree.
