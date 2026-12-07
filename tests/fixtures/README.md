# Recorded clip fixtures

Clips are recorded from the Dahua sub stream and tracked with git LFS
(`.gitattributes` covers `*.mkv`, `*.mp4`, `*.jpg`, `*.png` in this folder).
Record with:

```
ffmpeg -rtsp_transport tcp -i "rtsp://$DAHUA_USER:$DAHUA_PASS@192.168.86.52:554/cam/realmonitor?channel=1&subtype=1" -t 45 -c copy tests/fixtures/<name>.mkv
```

`tests/clips.py` skips any test whose clip is missing or is still an LFS
pointer, so the suite runs without them.

## Clips the suite expects

| File | Phase | Duration | Conditions | Must be in frame |
|------|-------|----------|------------|------------------|
| `car-day-plate.mkv` | 2, 4 | 30 to 45 s | Daylight, sub stream (704x576), camera static | Exactly one car driving through the detection zone, plate readable to a human in the sub stream, no other vehicles or people. Record the plate text in `car-day-plate.txt` beside it. |
| `car-night-plate.mkv` | 4 | 30 to 45 s | After dark, IR on | Same as above at night. Plate text in `car-night-plate.txt`. |
| `person-day-enrolled.mkv` | 2, 4 | 30 to 45 s | Daylight | One person who will be enrolled walking toward and past the camera, face visible and larger than about 40 px in the sub stream for at least 2 s. No other people. |
| `person-day-unknown.mkv` | 4 | 30 to 45 s | Daylight | One person who will not be enrolled, same framing. |
| `enroll/<subject>/{1..5}.jpg` | 4 | n/a | Any | Three to five clear photos of the enrolled subject, frontal and slight angles, for gallery enrollment. |
| `empty-day.mkv` | 2 | 30 s | Daylight | The scene with nothing moving, for the no-false-track check. |

Night fixtures are kept separate because the camera switches to IR and both
plates and faces look different; the design expects a lower face-match rate
after dark.
