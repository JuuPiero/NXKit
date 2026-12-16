// NXKit - TLS of client sockets for platforms whose system has no TLS service (the PS Vita): net.cpp calls these, the
// app's platform side implements them (com.pia.vita of PiaEngine: mbedTLS). On the Switch net.cpp uses libnx's ssl.
#pragma once

namespace nxk {
namespace tls {

struct Session;
// starts TLS on a connected non-blocking socket (it stays the caller's); null = failed
Session* open(int fd, const char* host);
// 1 = done, 0 = going on, -1 = failed (a refused certificate too)
int handshake(Session* s);
// bytes sent / received, 0 = would block, -1 = failed or closed by the peer
int write(Session* s, const void* p, int n);
int read(Session* s, void* p, int n);
void close(Session* s);
const char* lastError();

}  // namespace tls
}  // namespace nxk
