# Caddy with the rate-limit module, which the stock image does not have.
# The module publishes no releases that track Caddy's, so it is pinned to
# the last commit written against Caddy 2.8; move both together.
FROM caddy:2.8-builder AS build
RUN xcaddy build v2.8.4 \
    --with github.com/mholt/caddy-ratelimit@12435ecef5dbb1b137eb68002b85d775a9d5cdb2

FROM caddy:2.8
COPY --from=build /usr/bin/caddy /usr/bin/caddy
