"""Edge agent: pulls RTSP from cameras on the LAN and ships only small artifacts.

The agent is the only component that ever sees raw video. It decodes streams,
writes thumbnails (and, from phase 2, detection crops) to local disk, and
later posts events outbound to the API. Nothing here listens for inbound
connections except the LAN-only metrics endpoint.
"""
