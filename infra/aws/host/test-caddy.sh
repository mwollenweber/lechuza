#!/usr/bin/env bash
# Run the host's Caddyfile in the host's Caddy image (caddy/Dockerfile, built
# here) beside a dummy upstream and check who is answered what: a stranger
# while the UI is home-only, a visitor once it is public, the home address, an
# edge site, and anyone past the request rates. The Caddyfile is the only thing
# between the internet and the API's write routes and sign-in page, so its
# rules are tested like code. Needs Docker; CI runs it (.github/workflows/ci.yml).
#
#   infra/aws/host/test-caddy.sh
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
net="lechuza-caddy-test-$$"
proxy="lechuza-caddy-test-proxy-$$"
upstream="lechuza-caddy-test-api-$$"
clients=("lechuza-caddy-client-a-$$" "lechuza-caddy-client-b-$$" "lechuza-caddy-client-c-$$")
port="${CADDY_TEST_PORT:-18443}"
# TEST-NET-3: an address no request in this test comes from.
elsewhere=203.0.113.7/32
everyone=0.0.0.0/0
failures=0
# The rate limits need the module the stock image lacks.
image="${CADDY_TEST_IMAGE:-lechuza-caddy}"

cleanup() {
  docker rm -f "$proxy" "$upstream" "${clients[@]}" >/dev/null 2>&1 || true
  docker network rm "$net" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup
docker build -q -t "$image" "$here/caddy" >/dev/null
docker network create "$net" >/dev/null
# Stands in for the API: answers 200 to any method and path, and says in the
# body what the proxy put in X-Lechuza-View-Only and left in Cookie.
docker run -d --name "$upstream" --network "$net" --network-alias api caddy:2.8 \
  caddy respond --listen :8000 --body 'view-only={http.request.header.X-Lechuza-View-Only} cookie={http.request.header.Cookie}' >/dev/null

# serve ALLOWED PUBLIC AGENTS: (re)start the proxy with those address lists.
serve() {
  docker rm -f "$proxy" >/dev/null 2>&1 || true
  docker run -d --name "$proxy" --network "$net" --network-alias proxy -p "127.0.0.1:$port:443" \
    -e LECHUZA_SITE=localhost -e LECHUZA_TLS_ISSUER=internal \
    -e LECHUZA_ALLOWED_CIDRS="$1" -e LECHUZA_PUBLIC_CIDRS="$2" -e LECHUZA_AGENT_CIDRS="$3" \
    -v "$here/Caddyfile:/etc/caddy/Caddyfile:ro" "$image" >/dev/null
  for _ in $(seq 1 40); do
    if [ "$(status GET /)" != 000 ]; then return 0; fi
    sleep 0.5
  done
  echo "caddy did not start:" >&2
  docker logs "$proxy" >&2 || true
  exit 1
}

# status METHOD PATH: the HTTP status the proxy answers, 000 when it does not.
status() {
  curl -sk --path-as-is -o /dev/null -w '%{http_code}' -X "$1" \
    --resolve "localhost:$port:127.0.0.1" "https://localhost:$port$2" || true
}

# expect WHO CODE METHOD PATH...: every path answers CODE to METHOD.
expect() {
  local who="$1" code="$2" method="$3" path got
  shift 3
  for path in "$@"; do
    got="$(status "$method" "$path")"
    if [ "$got" != "$code" ]; then
      echo "FAIL $who: $method $path answered $got, expected $code" >&2
      failures=$((failures + 1))
    fi
  done
}

# marked WHO VALUE SENT COOKIE PATH...: the API is told X-Lechuza-View-Only is
# VALUE (empty for absent) although the client sent SENT in that header, and
# gets COOKIE (empty for none) of the session cookie the client sent.
marked() {
  local who="$1" value="$2" sent="$3" cookie="$4" path got
  shift 4
  for path in "$@"; do
    got="$(curl -sk -H "X-Lechuza-View-Only: $sent" -H "Cookie: lechuza_session=abc" \
      --resolve "localhost:$port:127.0.0.1" "https://localhost:$port$path" || true)"
    if [ "$got" != "view-only=$value cookie=$cookie" ]; then
      echo "FAIL $who: GET $path reached the API with '$got', expected 'view-only=$value cookie=$cookie'" >&2
      failures=$((failures + 1))
    fi
  done
}

# limited WHO METHOD PATH N: N requests in a row get through, and the next is refused 429.
limited() {
  local who="$1" method="$2" path="$3" n="$4" urls=() codes
  for _ in $(seq 0 "$n"); do urls+=(-o /dev/null "https://localhost:$port$path"); done
  # One curl, one connection: the N+1 requests land well inside the 10 s window.
  codes="$(curl -sk -w '%{http_code}\n' -X "$method" \
    --resolve "localhost:$port:127.0.0.1" "${urls[@]}" || true)"
  if [ "$(head -n "$n" <<<"$codes" | grep -vc '^200$')" != 0 ] ||
    [ "$(tail -n 1 <<<"$codes")" != 429 ]; then
    echo "FAIL $who: $n x $method $path then one more answered $(sort <<<"$codes" | uniq -c | tr -s ' \n' ' '), expected $n x 200 then 429" >&2
    failures=$((failures + 1))
  fi
}

pages=(/ /timeline "/timeline?kind=person" /stats /search /static/lechuza.js /img/x/frame.jpg /plate/ABC123)
signin=(/login "/login?next=/" /LOGIN /login/ //login /./login /x/../login /account /account/password /users /users/new)
writes=(/label /login /logout /event/x/delete /identity/x /cameras/new /account/password /tags/add)
agent=(/v1/agent/events /v1/agent/heartbeat)

# Home-only, as deployed until public_cidrs is set: a stranger gets nothing.
serve "$elsewhere" "" "$elsewhere"
expect stranger 403 GET "${pages[@]}" "${signin[@]}" "${agent[@]}"
expect stranger 403 POST "${writes[@]}" "${agent[@]}"

# Public: a visitor reads pages and images, and nothing else.
serve "$elsewhere" "$everyone" "$elsewhere"
expect visitor 200 GET "${pages[@]}"
expect visitor 403 GET "${signin[@]}" "${agent[@]}"
expect visitor 403 POST "${writes[@]}" "${pages[@]}" "${agent[@]}"
expect visitor 403 PUT /label
expect visitor 403 DELETE /event/x
expect visitor 403 PATCH /identity/x
expect visitor 403 OPTIONS /
# The API is told so, a visitor cannot say otherwise, and no cookie gets through.
marked visitor 1 0 "" / /img/x/frame.jpg
marked visitor 1 "" "" /timeline

# Home: everything the UI has, and still not the agent API.
serve "$everyone" "" "$elsewhere"
expect home 200 GET "${pages[@]}" /login /account /users
expect home 200 POST "${writes[@]}"
expect home 403 GET "${agent[@]}"
expect home 403 POST "${agent[@]}"
marked home "" 1 lechuza_session=abc / /img/x/frame.jpg

# An edge site: the agent API only.
serve "$elsewhere" "" "$everyone"
expect edge 200 POST "${agent[@]}"
expect edge 200 GET /v1/agent/cameras
expect edge 403 GET "${pages[@]}" /login
expect edge 403 POST "${writes[@]}"

# Past the request rates (Caddyfile, rate_limit), each counted apart: an
# address's pages, then its agent requests. Each serve starts the counts afresh.
serve "$everyone" "" "$elsewhere"
limited home GET /timeline 449 # 450 a page, less the GET / serve waited on
serve "$elsewhere" "" "$everyone"
limited edge POST /v1/agent/heartbeat 500

# Separate containers provide real source addresses on the Docker network;
# forwarded headers cannot represent clients for Caddy's remote_ip matcher.
# Keep the clients running across requests so startup time is outside the window.
for client in "${clients[@]}"; do
  docker run -d --name "$client" --network "$net" --entrypoint sh curlimages/curl:8.10.1 \
    -c 'while :; do sleep 3600; done' >/dev/null
done

# batch CLIENT METHOD PATH COUNT CODE: send all requests on one connection.
# A failed request or a different status is an explicit test failure.
batch() {
  local client="$1" method="$2" path="$3" count="$4" expected="$5" codes
  codes="$(docker exec "$client" sh -c '
    count="$1" method="$2" path="$3"
    set --
    i=0
    while [ "$i" -lt "$count" ]; do
      set -- "$@" -o /dev/null "https://localhost$path"
      i=$((i + 1))
    done
    exec curl -sk --noproxy "*" --connect-to localhost:443:proxy:443 --http1.1 -w "%{http_code}\n" -X "$method" "$@"
  ' sh "$count" "$method" "$path")" || {
    echo "FAIL $client: request batch failed" >&2
    failures=$((failures + 1))
    return
  }
  if [ "$(grep -c "^$expected$" <<<"$codes" || true)" -ne "$count" ]; then
    echo "FAIL $client: $count x $method $path expected $expected, got $(sort <<<"$codes" | uniq -c | tr -s ' \n' ' ')" >&2
    failures=$((failures + 1))
  fi
}

serve "$elsewhere" "$everyone" "$everyone"
window_start=$SECONDS
# Rejected visitor writes and agent requests must not count toward pages.
# A large page can produce 200 image requests; two such bursts fit.
batch "${clients[0]}" POST /label 300 403
batch "${clients[0]}" POST /v1/agent/heartbeat 10 200
batch "${clients[0]}" GET /timeline 450 200
# These 429s must not consume the shared 1000-page quota.
batch "${clients[0]}" GET /timeline 300 429
batch "${clients[1]}" GET /timeline 450 200
batch "${clients[2]}" GET /timeline 99 200 # plus serve's readiness request
batch "${clients[2]}" GET /timeline 1 429
if [ "$((SECONDS - window_start))" -ge 10 ]; then
  echo 'FAIL shared page limit test exceeded its 10 second window' >&2
  failures=$((failures + 1))
fi

# The coarse ingress cap includes refused attempts to bound per-IP state.
serve "$elsewhere" "$everyone" "$everyone"
window_start=$SECONDS
batch "${clients[0]}" GET /timeline 450 200
batch "${clients[0]}" GET /timeline 2549 429 # plus serve's readiness request
batch "${clients[1]}" GET /timeline 1 429
batch "${clients[1]}" POST /v1/agent/heartbeat 1 200
if [ "$((SECONDS - window_start))" -ge 10 ]; then
  echo 'FAIL coarse page limit test exceeded its 10 second window' >&2
  failures=$((failures + 1))
fi

# Rate-limit rejections should not each reach CloudWatch. Other errors must
# still be logged, with the agent key removed from the request headers.
if docker logs "$proxy" 2>&1 | grep -q 'rate limit exceeded'; then
  echo 'FAIL rate-limit rejections were logged at INFO' >&2
  failures=$((failures + 1))
fi
docker stop "$upstream" >/dev/null
curl -sk -o /dev/null -H 'X-Agent-Key: test-secret-never-log' \
  --resolve "localhost:$port:127.0.0.1" "https://localhost:$port/v1/agent/heartbeat" || true
logs="$(docker logs "$proxy" 2>&1)"
if ! grep -q '"status":502' <<<"$logs" || grep -q 'test-secret-never-log' <<<"$logs"; then
  echo 'FAIL upstream error missing or agent key present in logs' >&2
  failures=$((failures + 1))
fi

if [ "$failures" -gt 0 ]; then
  echo "$failures Caddy rule check(s) failed" >&2
  exit 1
fi
echo "Caddy rules: all checks passed"
