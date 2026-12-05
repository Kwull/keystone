#!/bin/sh
set -eu

ACCESS_SCRIPT=${KEYSTONE_PG_ACCESS_SCRIPT:-/docker-entrypoint-initdb.d/02-ssl.sh}
ROLES_SQL=${KEYSTONE_PG_ROLES_SQL:-/docker-entrypoint-initdb.d/01-protect.sql}

# Make sure the rotation role exists in a cluster created before it was added. A private
# server with no TCP listener is started for this, so nothing can connect in between.
ensure_roles() {
  socket_dir=$(mktemp -d)
  chown postgres:postgres "$socket_dir"
  gosu postgres pg_ctl -D "$PGDATA" -w -s \
    -o "-c listen_addresses='' -c unix_socket_directories=$socket_dir" start
  status=0
  gosu postgres psql -X -q -v ON_ERROR_STOP=1 -v keystone_roles_only=1 \
    -h "$socket_dir" -U postgres -d postgres -f "$ROLES_SQL" || status=$?
  gosu postgres pg_ctl -D "$PGDATA" -w -s -m fast stop
  rmdir "$socket_dir"
  return "$status"
}

# Reject invalid peers before initdb creates PG_VERSION. A restart after that
# point would otherwise skip the init scripts, including pg_hba.conf setup.
case "${1:-}" in
  postgres|-*)
    if [ -n "${KEYSTONE_CONTROLLER_TRUSTED_PEERS:-}" ]; then
      python3 -I -m keystone.peer_networks >/dev/null
    fi
    if [ -s "${PGDATA:?}/PG_VERSION" ]; then
      # The init scripts run only for an empty data directory. Reapply the TLS and access
      # rules on every start, so a changed controller or trusted peer takes effect, a peer
      # removed from the list loses access, and a first start that was interrupted before
      # 02-ssl.sh does not leave the image's open defaults in place.
      sh "$ACCESS_SCRIPT"
      ensure_roles
    fi
    ;;
esac

exec docker-entrypoint.sh "$@"
