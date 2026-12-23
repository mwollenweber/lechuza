"""Ring's app API: sign-in, the account's cameras, and tickets for live view.

Ring publishes no API for people who own its cameras. These are the calls
Ring's own apps make, as two open-source clients document them
(python-ring-doorbell and ring-client-api); Ring can change them without
notice. Standard library only, so the API (which holds the Ring grant) and
the edge (which streams) can both use it.
"""
