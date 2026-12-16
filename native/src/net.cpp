// NXKit - networking (see nxk/net.h): libnx BSD sockets (TLS: the ssl service), WebSocket (RFC 6455) and an HTTP/1.1 client.
// Also builds for the PS Vita (VitaSDK sockets; TLS: nxk/tls.h): com.pia.vita of PiaEngine compiles this file.
#include <nxk/net.h>
#include <nxk/platform.h>
#include <nxk/tls.h>
#ifdef __vita__
#include <psp2/kernel/rng.h>
#include <psp2/net/net.h>
#include <psp2/net/netctl.h>
#include <psp2/sysmodule.h>
#else
#include <switch.h>
#endif
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace nxk {
namespace net {

// ---------------------------------------------------------------- service, errors, addresses

namespace {
std::string g_error;
int g_init = 0;  // 0 = not tried, 1 = up, -1 = failed
#ifdef __vita__
void randomGet(void* out, size_t n) { sceKernelGetRandomNumber(out, (SceSize)n); }
#else
bool g_nifm = false;
#endif

void setError(const char* what, int err = 0) {
    char line[160];
    if (err) snprintf(line, sizeof line, "%s (%s)", what, strerror(err));
    else snprintf(line, sizeof line, "%s", what);
    g_error = line;
}

bool wouldBlock(int e) { return e == EAGAIN || e == EWOULDBLOCK || e == EINPROGRESS; }

void nonBlocking(int fd) {
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

bool parseAddr(const char* addr, uint32_t& ip) {
    if (!addr || !*addr) {
        ip = 0;
        return true;
    }
    return resolve(addr, ip);
}

sockaddr_in sockAddr(uint32_t ip, uint16_t port) {
    sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(ip);
    return a;
}

uint16_t boundPort(int fd) {
    if (fd < 0) return 0;
    sockaddr_in a;
    socklen_t len = sizeof a;
    if (getsockname(fd, (sockaddr*)&a, &len) != 0) return 0;
    return ntohs(a.sin_port);
}

double nowMs() { return platform::nowMs(); }

std::string lower(std::string s) {
    for (char& c : s) c = (char)tolower((unsigned char)c);
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) b--;
    return s.substr(a, b - a);
}

uint16_t defaultPort(const std::string& scheme) { return scheme == "https" || scheme == "wss" ? 443 : 80; }

// "scheme://host[:port][/path]" → parts
bool splitUrl(const std::string& url, std::string& scheme, std::string& host, uint16_t& port, std::string& path) {
    size_t s = url.find("://");
    if (s == std::string::npos) return false;
    scheme = lower(url.substr(0, s));
    size_t h = s + 3;
    size_t slash = url.find_first_of("/?#", h);
    std::string auth = url.substr(h, slash == std::string::npos ? std::string::npos : slash - h);
    path = slash == std::string::npos ? "/" : url.substr(slash);
    if (!path.empty() && path[0] != '/') path = "/" + path;
    size_t hash = path.find('#');
    if (hash != std::string::npos) path.resize(hash);
    size_t at = auth.rfind('@');
    if (at != std::string::npos) auth = auth.substr(at + 1);
    size_t colon = auth.rfind(':');
    port = defaultPort(scheme);
    if (colon != std::string::npos) {
        int p = atoi(auth.c_str() + colon + 1);
        if (p <= 0 || p > 65535) return false;
        port = (uint16_t)p;
        auth.resize(colon);
    }
    host = auth;
    return !host.empty();
}

// end of an HTTP head ("\r\n\r\n") in `in`, npos when incomplete
size_t headEnd(const std::vector<uint8_t>& in) {
    for (size_t i = 3; i < in.size(); i++)
        if (in[i] == '\n' && in[i - 1] == '\r' && in[i - 2] == '\n' && in[i - 3] == '\r') return i + 1;
    return std::string::npos;
}

// head lines (first line apart); names lower case
void parseHeaders(const std::string& head, std::string& first, std::vector<std::pair<std::string, std::string>>& out) {
    size_t at = 0;
    bool firstLine = true;
    while (at < head.size()) {
        size_t e = head.find("\r\n", at);
        if (e == std::string::npos) e = head.size();
        std::string line = head.substr(at, e - at);
        at = e + 2;
        if (line.empty()) continue;
        if (firstLine) {
            first = line;
            firstLine = false;
            continue;
        }
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        out.emplace_back(lower(trim(line.substr(0, c))), trim(line.substr(c + 1)));
    }
}

std::string headerOf(const std::vector<std::pair<std::string, std::string>>& h, const char* name) {
    std::string n = lower(name), r;
    for (const auto& kv : h)
        if (kv.first == n) r += (r.empty() ? "" : ", ") + kv.second;
    return r;
}

bool hasToken(const std::string& value, const char* token) {
    std::string v = lower(value), t = lower(token);
    size_t at = 0;
    while (at <= v.size()) {
        size_t e = v.find(',', at);
        if (e == std::string::npos) e = v.size();
        if (trim(v.substr(at, e - at)) == t) return true;
        at = e + 1;
    }
    return false;
}

const char* kWsGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

std::string acceptKey(const std::string& key) {
    std::string s = key + kWsGuid;
    uint8_t h[20];
    sha1((const uint8_t*)s.data(), s.size(), h);
    return base64(h, 20);
}
}  // namespace

bool init() {
    if (g_init) return g_init > 0;
#ifdef __vita__
    sceSysmoduleLoadModule(SCE_SYSMODULE_NET);
    static char memory[512 * 1024];  // every socket buffer of the app
    SceNetInitParam p = {memory, sizeof memory, 0};
    const int r = sceNetShowNetstat() == 0 ? 0 : sceNetInit(&p);  // (0: already up)
    if (r >= 0) sceNetCtlInit();
    g_init = r >= 0 ? 1 : -1;
#else
    Result r = socketInitializeDefault();
    g_init = R_SUCCEEDED(r) ? 1 : -1;
#endif
    if (g_init < 0) {
        char line[64];
        snprintf(line, sizeof line, "socketInitialize failed (0x%x)", (unsigned)r);
        g_error = line;
        platform::log(line);
    }
    return g_init > 0;
}

const char* lastError() { return g_error.c_str(); }

bool resolve(const char* host, uint32_t& ip) {
    if (!host || !*host) {
        setError("empty host name");
        return false;
    }
    in_addr a;
    if (inet_pton(AF_INET, host, &a) == 1) {
        ip = ntohl(a.s_addr);
        return true;
    }
    if (!init()) return false;
    addrinfo hints, *res = nullptr;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_INET;
    int rc = getaddrinfo(host, nullptr, &hints, &res);
    if (rc != 0 || !res) {
        g_error = std::string("cannot resolve ") + host;
        return false;
    }
    ip = ntohl(((sockaddr_in*)res->ai_addr)->sin_addr.s_addr);
    freeaddrinfo(res);
    return true;
}

std::string ipString(uint32_t ip) {
    char s[20];
    snprintf(s, sizeof s, "%u.%u.%u.%u", (unsigned)(ip >> 24), (unsigned)(ip >> 16 & 255), (unsigned)(ip >> 8 & 255), (unsigned)(ip & 255));
    return s;
}

uint32_t localIp() {
#ifdef __vita__
    SceNetCtlInfo info{};
    in_addr a{};
    if (!init() || sceNetCtlInetGetInfo(SCE_NETCTL_INFO_GET_IP_ADDRESS, &info) < 0 || inet_pton(AF_INET, info.ip_address, &a) != 1) return 0;
    return ntohl(a.s_addr);
#else
    if (!g_nifm) g_nifm = R_SUCCEEDED(nifmInitialize(NifmServiceType_User));
    if (!g_nifm) return 0;
    u32 addr = 0;
    if (R_FAILED(nifmGetCurrentIpAddress(&addr))) return 0;
    return ntohl(addr);
#endif
}

// ---------------------------------------------------------------- TCP

#ifdef __vita__
// TLS of a client socket: the platform side's library (nxk/tls.h)
struct TcpSocket::Tls {
    std::string host;
    tls::Session* session = nullptr;
    bool done = false;
    ~Tls() { tls::close(session); }
};
int TcpSocket::pollTls() {
    if (!tls_->session) tls_->session = tls::open(fd_, tls_->host.c_str());
    const int r = tls_->session ? tls::handshake(tls_->session) : -1;
    if (r < 0) setError(tls::lastError());
    tls_->done = r > 0;
    return r;
}
#else
// TLS of a client socket (libnx ssl service). The service works on its own duplicate of the socket
// (DoNotCloseSocket: fd_ stays ours); every call returns at once (SslIoMode_NonBlocking)
struct TcpSocket::Tls {
    std::string host;
    SslConnection conn = {};
    bool started = false, done = false;
    int dupFd = -1;  // a duplicate the service handed back (closed after the connection)
    ~Tls() {
        if (started) sslConnectionClose(&conn);
        if (dupFd >= 0) ::close(dupFd);
    }
};

namespace {
constexpr Result kSslWouldBlock = MAKERESULT(123, 204);
SslContext g_sslContext;
int g_ssl = 0;  // 0 = not tried, 1 = up, -1 = failed

void setSslError(const char* what, Result r) {
    char line[96];
    snprintf(line, sizeof line, "%s (%04d-%04d)", what, 2000 + (int)R_MODULE(r), (int)R_DESCRIPTION(r));
    g_error = line;
}

bool initSsl() {
    if (g_ssl) {
        if (g_ssl < 0) g_error = "TLS is not available";
        return g_ssl > 0;
    }
    Result r = sslInitialize(3);
    if (R_SUCCEEDED(r)) r = sslCreateContext(&g_sslContext, hosversionAtLeast(11, 0, 0) ? SslVersion_TlsV12 | SslVersion_TlsV13 : SslVersion_TlsV12);
    g_ssl = R_SUCCEEDED(r) ? 1 : -1;
    if (g_ssl < 0) {
        setSslError("the ssl service failed", r);
        platform::log(g_error.c_str());
    }
    return g_ssl > 0;
}
}  // namespace

// the TLS handshake of a connected socket: 1 = done, 0 = going on, -1 = failed
int TcpSocket::pollTls() {
    if (!tls_->started) {
        if (!initSsl()) return -1;
        Result r = sslContextCreateConnection(&g_sslContext, &tls_->conn);
        if (R_FAILED(r)) {
            setSslError("TLS connection failed", r);
            return -1;
        }
        tls_->started = true;
        r = sslConnectionSetOption(&tls_->conn, SslOptionType_DoNotCloseSocket, true);
        if (R_SUCCEEDED(r)) {
            errno = 0;
            tls_->dupFd = socketSslConnectionSetSocketDescriptor(&tls_->conn, fd_);
            if (tls_->dupFd < 0 && errno != ENOENT) {
                setError("TLS socket failed", errno);
                return -1;
            }
            if (tls_->dupFd == fd_) tls_->dupFd = -1;
            r = sslConnectionSetHostName(&tls_->conn, tls_->host.c_str(), (u32)tls_->host.size());
        }
        if (R_SUCCEEDED(r)) r = sslConnectionSetVerifyOption(&tls_->conn, SslVerifyOption_PeerCa | SslVerifyOption_HostName | SslVerifyOption_DateCheck);
        if (R_SUCCEEDED(r)) r = sslConnectionSetIoMode(&tls_->conn, SslIoMode_NonBlocking);
        if (R_FAILED(r)) {
            setSslError("TLS setup failed", r);
            return -1;
        }
    }
    const Result r = sslConnectionDoHandshake(&tls_->conn, nullptr, nullptr, nullptr, 0);
    if (r == kSslWouldBlock) return 0;
    if (R_FAILED(r)) {
        const Result why = sslConnectionGetVerifyCertError(&tls_->conn);  // (a certificate that was refused)
        setSslError(R_FAILED(why) ? "the server's certificate was refused" : "TLS handshake failed", R_FAILED(why) ? why : r);
        return -1;
    }
    tls_->done = true;
    return 1;
}
#endif

TcpSocket& TcpSocket::operator=(TcpSocket&& o) noexcept {
    if (this != &o) {
        close();
        fd_ = o.fd_;
        tls_ = o.tls_;
        connecting_ = o.connecting_;
        o.fd_ = -1;
        o.tls_ = nullptr;
        o.connecting_ = false;
    }
    return *this;
}

bool TcpSocket::connect(const char* host, uint16_t port, bool tls) {
    close();
    if (!init()) return false;
    if (tls && strlen(host ? host : "") > 254) {
        setError("host name too long");
        return false;
    }
    uint32_t ip;
    if (!resolve(host, ip)) return false;
    fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) {
        setError("socket failed", errno);
        return false;
    }
    nonBlocking(fd_);
    int one = 1;
    setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    sockaddr_in a = sockAddr(ip, port);
    if (::connect(fd_, (sockaddr*)&a, sizeof a) != 0 && !wouldBlock(errno)) {
        setError("connect failed", errno);
        close();
        return false;
    }
    connecting_ = true;
    if (tls) {
        tls_ = new Tls();
        tls_->host = host;
    }
    return true;
}

int TcpSocket::pollConnect() {
    if (fd_ < 0) return -1;
    if (!connecting_) return tls_ && !tls_->done ? pollTls() : 1;
    pollfd p;
    p.fd = fd_;
    p.events = POLLOUT;
    p.revents = 0;
    int r = poll(&p, 1, 0);
    if (r < 0) {
        setError("poll failed", errno);
        return -1;
    }
    int err = 0;
    socklen_t len = sizeof err;
    // (asked even while nothing is ready: poll() never reports a refused connection in Vita3K)
    getsockopt(fd_, SOL_SOCKET, SO_ERROR, &err, &len);
    if (r == 0 && !err) return 0;
    if (err || (p.revents & (POLLERR | POLLHUP))) {
        setError("connection refused", err ? err : ECONNREFUSED);
        return -1;
    }
    connecting_ = false;
    return tls_ ? pollTls() : 1;
}

bool TcpSocket::listen(const char* addr, uint16_t port, int backlog) {
    close();
    if (!init()) return false;
    uint32_t ip;
    if (!parseAddr(addr, ip)) return false;
    fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) {
        setError("socket failed", errno);
        return false;
    }
    int one = 1;
    setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a = sockAddr(ip, port);
    if (::bind(fd_, (sockaddr*)&a, sizeof a) != 0 || ::listen(fd_, backlog) != 0) {
        setError("listen failed", errno);
        close();
        return false;
    }
    nonBlocking(fd_);
    return true;
}

bool TcpSocket::accept(TcpSocket& out, uint32_t* fromIp) {
    if (fd_ < 0) return false;
    sockaddr_in a;
    socklen_t len = sizeof a;
    int fd = ::accept(fd_, (sockaddr*)&a, &len);
    if (fd < 0) return false;
    nonBlocking(fd);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    out.close();
    out.fd_ = fd;
    out.connecting_ = false;
    if (fromIp) *fromIp = ntohl(a.sin_addr.s_addr);
    return true;
}

int TcpSocket::send(const uint8_t* p, int n) {
    if (fd_ < 0) return -1;
    if (n <= 0 || connecting_) return 0;
#ifdef __vita__
    if (tls_) {
        const int r = tls_->done ? tls::write(tls_->session, p, n) : 0;
        if (r < 0) setError(tls::lastError());
        return r;
    }
#else
    if (tls_) {
        if (!tls_->done) return 0;
        u32 sent = 0;
        const Result rc = sslConnectionWrite(&tls_->conn, p, (u32)(n > 16384 ? 16384 : n), &sent);  // (one TLS record)
        if (rc == kSslWouldBlock) return 0;
        if (R_FAILED(rc)) {
            setSslError("TLS send failed", rc);
            return -1;
        }
        return (int)sent;
    }
#endif
    ssize_t r = ::send(fd_, p, (size_t)n, 0);
    if (r < 0) {
        if (wouldBlock(errno)) return 0;
        setError("send failed", errno);
        return -1;
    }
    return (int)r;
}

int TcpSocket::recv(uint8_t* p, int n) {
    if (fd_ < 0) return -1;
    if (connecting_) return 0;
#ifdef __vita__
    if (tls_) {
        const int r = tls_->done ? tls::read(tls_->session, p, n) : 0;
        if (r < 0) setError(tls::lastError());
        return r;
    }
#else
    if (tls_) {
        if (!tls_->done) return 0;
        u32 got = 0;
        const Result rc = sslConnectionRead(&tls_->conn, p, (u32)n, &got);
        if (rc == kSslWouldBlock) return 0;
        if (R_FAILED(rc)) {
            setSslError("TLS receive failed", rc);
            return -1;
        }
        return got ? (int)got : -1;  // 0 = closed by the peer
    }
#endif
    ssize_t r = ::recv(fd_, p, (size_t)n, 0);
    if (r == 0) return -1;  // orderly shutdown by the peer
    if (r < 0) {
        if (wouldBlock(errno)) return 0;
        setError("recv failed", errno);
        return -1;
    }
    return (int)r;
}

void TcpSocket::close() {
    delete tls_;
    tls_ = nullptr;
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    connecting_ = false;
}

uint16_t TcpSocket::localPort() const { return boundPort(fd_); }

// ---------------------------------------------------------------- UDP

bool UdpSocket::bind(const char* addr, uint16_t port) {
    close();
    if (!init()) return false;
    uint32_t ip;
    if (!parseAddr(addr, ip)) return false;
    fd_ = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd_ < 0) {
        setError("socket failed", errno);
        return false;
    }
    int one = 1;
    setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    setsockopt(fd_, SOL_SOCKET, SO_BROADCAST, &one, sizeof one);
    sockaddr_in a = sockAddr(ip, port);
    if (::bind(fd_, (sockaddr*)&a, sizeof a) != 0) {
        setError("bind failed", errno);
        close();
        return false;
    }
    nonBlocking(fd_);
    return true;
}

bool UdpSocket::sendTo(uint32_t ip, uint16_t port, const uint8_t* p, int n) {
    if (fd_ < 0) return false;
    sockaddr_in a = sockAddr(ip, port);
    ssize_t r = ::sendto(fd_, p, (size_t)n, 0, (sockaddr*)&a, sizeof a);
    if (r < 0) {
        if (!wouldBlock(errno)) setError("sendto failed", errno);
        return false;
    }
    return true;
}

int UdpSocket::recvFrom(uint8_t* p, int n, uint32_t& ip, uint16_t& port) {
    if (fd_ < 0) return -1;
    sockaddr_in a;
    socklen_t len = sizeof a;
    ssize_t r = ::recvfrom(fd_, p, (size_t)n, 0, (sockaddr*)&a, &len);
    if (r < 0) {
        if (wouldBlock(errno) || errno == ECONNREFUSED || errno == ECONNRESET) return 0;  // ICMP port unreachable of an earlier send
        setError("recvfrom failed", errno);
        return -1;
    }
    ip = ntohl(a.sin_addr.s_addr);
    port = ntohs(a.sin_port);
    return (int)r;
}

void UdpSocket::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

uint16_t UdpSocket::localPort() const { return boundPort(fd_); }

// ---------------------------------------------------------------- WebSocket

bool WebSocket::connect(const char* url) {
    abort();
    error_.clear();
    closeReason_.clear();
    closeCode_ = 0;
    inbox_.clear();
    inboxHead_ = 0;
    server_ = false;
    peerClosed_ = false;
    std::string scheme;
    if (!splitUrl(url ? url : "", scheme, host_, port_, path_)) {
        fail("invalid WebSocket URL");
        return false;
    }
    tls_ = scheme == "wss";
    if (!tls_ && scheme != "ws") {
        fail("the URL scheme must be ws:// or wss://");
        return false;
    }
    if (!sock_.connect(host_.c_str(), port_, tls_)) {
        fail(lastError());
        return false;
    }
    uint8_t nonce[16];
    randomGet(nonce, sizeof nonce);
    key_ = base64(nonce, sizeof nonce);
    state_ = Connecting;
    return true;
}

void WebSocket::acceptSocket(TcpSocket&& s, uint32_t ip, const std::string& expectPath) {
    abort();
    sock_ = std::move(s);
    peerIp_ = ip;
    expectPath_ = expectPath;
    server_ = true;
    peerClosed_ = false;
    error_.clear();
    state_ = Handshake;
}

void WebSocket::fail(const char* why) {
    error_ = why ? why : "error";
    sock_.close();
    state_ = Closed;
}

void WebSocket::abort() {
    sock_.close();
    state_ = Closed;
    out_.clear();
    outAt_ = 0;
    in_.clear();
    partial_.clear();
}

// sends what is queued, reads what arrived
void WebSocket::pump() {
    while (outAt_ < out_.size()) {
        int n = sock_.send(out_.data() + outAt_, (int)(out_.size() - outAt_));
        if (n < 0) {
            peerClosed_ = true;
            break;
        }
        if (n == 0) break;
        outAt_ += (size_t)n;
    }
    if (outAt_ == out_.size()) {
        out_.clear();
        outAt_ = 0;
    } else if (outAt_ > 65536) {
        out_.erase(out_.begin(), out_.begin() + (long)outAt_);
        outAt_ = 0;
    }
    uint8_t buf[8192];
    for (;;) {
        int n = sock_.recv(buf, sizeof buf);
        if (n < 0) {
            peerClosed_ = true;
            break;
        }
        if (n == 0) break;
        in_.insert(in_.end(), buf, buf + n);
    }
}

bool WebSocket::handshakeClient() {
    size_t end = headEnd(in_);
    if (end == std::string::npos) return true;
    std::string head((const char*)in_.data(), end), first;
    in_.erase(in_.begin(), in_.begin() + (long)end);
    std::vector<std::pair<std::string, std::string>> h;
    parseHeaders(head, first, h);
    int status = 0;
    sscanf(first.c_str(), "HTTP/%*d.%*d %d", &status);
    if (status != 101) {
        char m[64];
        snprintf(m, sizeof m, "handshake refused (HTTP %d)", status);
        fail(m);
        return false;
    }
    if (headerOf(h, "sec-websocket-accept") != acceptKey(key_)) {
        fail("bad Sec-WebSocket-Accept");
        return false;
    }
    state_ = Open;
    return true;
}

bool WebSocket::handshakeServer() {
    size_t end = headEnd(in_);
    if (end == std::string::npos) {
        if (in_.size() > 16384) fail("handshake too large");
        return state_ != Closed;
    }
    std::string head((const char*)in_.data(), end), first;
    in_.erase(in_.begin(), in_.begin() + (long)end);
    std::vector<std::pair<std::string, std::string>> h;
    parseHeaders(head, first, h);
    char method[16] = {0}, target[1024] = {0};
    sscanf(first.c_str(), "%15s %1023s", method, target);
    path_ = target;
    std::string bare = path_.substr(0, path_.find('?'));
    std::string key = headerOf(h, "sec-websocket-key");
    const char* refuse = nullptr;
    if (strcmp(method, "GET") != 0 || key.empty() || !hasToken(headerOf(h, "upgrade"), "websocket")) refuse = "400 Bad Request";
    else if (!expectPath_.empty() && expectPath_ != "/" && bare != expectPath_) refuse = "404 Not Found";
    std::string resp;
    if (refuse) {
        resp = std::string("HTTP/1.1 ") + refuse + "\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
    } else {
        resp = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + acceptKey(key) + "\r\n\r\n";
    }
    out_.insert(out_.end(), resp.begin(), resp.end());
    pump();
    if (refuse) {
        fail(refuse);
        return false;
    }
    state_ = Open;
    return true;
}

void WebSocket::frame(uint8_t opcode, const uint8_t* data, size_t n) {
    uint8_t h[14];
    size_t hl = 0;
    h[hl++] = (uint8_t)(0x80 | opcode);
    uint8_t maskBit = server_ ? 0 : 0x80;
    if (n < 126) {
        h[hl++] = (uint8_t)(maskBit | n);
    } else if (n < 65536) {
        h[hl++] = (uint8_t)(maskBit | 126);
        h[hl++] = (uint8_t)(n >> 8);
        h[hl++] = (uint8_t)n;
    } else {
        h[hl++] = (uint8_t)(maskBit | 127);
        for (int i = 7; i >= 0; i--) h[hl++] = (uint8_t)((uint64_t)n >> (i * 8));
    }
    uint8_t mask[4] = {0, 0, 0, 0};
    if (!server_) {
        randomGet(mask, 4);
        memcpy(h + hl, mask, 4);
        hl += 4;
    }
    out_.insert(out_.end(), h, h + hl);
    size_t at = out_.size();
    out_.insert(out_.end(), data, data + n);
    if (!server_)
        for (size_t i = 0; i < n; i++) out_[at + i] ^= mask[i & 3];
}

// complete frames out of in_; false once the connection ended
bool WebSocket::readFrames() {
    size_t at = 0;
    bool alive = true;
    while (alive) {
        size_t avail = in_.size() - at;
        if (avail < 2) break;
        const uint8_t* p = in_.data() + at;
        bool fin = (p[0] & 0x80) != 0;
        uint8_t op = p[0] & 0x0f;
        bool masked = (p[1] & 0x80) != 0;
        uint64_t len = p[1] & 0x7f;
        size_t hl = 2;
        if (len == 126) {
            if (avail < 4) break;
            len = (uint64_t)p[2] << 8 | p[3];
            hl = 4;
        } else if (len == 127) {
            if (avail < 10) break;
            len = 0;
            for (int i = 0; i < 8; i++) len = len << 8 | p[2 + i];
            hl = 10;
        }
        if (len > (64u << 20)) {
            fail("message too large");
            return false;
        }
        size_t maskAt = hl;
        if (masked) hl += 4;
        if (avail < hl + len) break;
        std::vector<uint8_t> payload(p + hl, p + hl + len);
        if (masked)
            for (size_t i = 0; i < payload.size(); i++) payload[i] ^= p[maskAt + (i & 3)];
        at += hl + (size_t)len;
        switch (op) {
            case 0x0:  // continuation
                partial_.insert(partial_.end(), payload.begin(), payload.end());
                if (fin) {
                    inbox_.emplace_back(std::move(partial_), partialOp_ == 0x2);
                    partial_.clear();
                }
                break;
            case 0x1:
            case 0x2:
                if (fin) {
                    inbox_.emplace_back(std::move(payload), op == 0x2);
                } else {
                    partial_ = std::move(payload);
                    partialOp_ = op;
                }
                break;
            case 0x8: {  // close
                closeCode_ = payload.size() >= 2 ? (uint16_t)(payload[0] << 8 | payload[1]) : 1005;
                closeReason_ = payload.size() > 2 ? std::string((const char*)payload.data() + 2, payload.size() - 2) : std::string();
                if (state_ == Open) {
                    // echo the peer's close, then end
                    uint8_t echo[2] = {(uint8_t)(closeCode_ >> 8), (uint8_t)closeCode_};
                    frame(0x8, echo, closeCode_ == 1005 ? 0 : 2);
                    pump();
                }
                sock_.close();
                state_ = Closed;
                alive = false;
                break;
            }
            case 0x9:  // ping → pong
                frame(0xA, payload.data(), payload.size());
                break;
            default:  // pong / reserved
                break;
        }
    }
    if (at) in_.erase(in_.begin(), in_.begin() + (long)at);
    return alive;
}

void WebSocket::update() {
    if (state_ == Closed) return;
    if (state_ == Connecting) {
        int r = sock_.pollConnect();
        if (r < 0) {
            fail(lastError());
            return;
        }
        if (r == 0) return;
        std::string req = "GET " + path_ + " HTTP/1.1\r\nHost: " + host_ + (port_ != (tls_ ? 443 : 80) ? ":" + std::to_string(port_) : std::string()) +
                          "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: " + key_ + "\r\nSec-WebSocket-Version: 13\r\n\r\n";
        out_.insert(out_.end(), req.begin(), req.end());
        state_ = Handshake;
    }
    pump();
    if (state_ == Handshake) {
        if (!(server_ ? handshakeServer() : handshakeClient())) return;
        if (state_ != Open) {
            if (peerClosed_) fail("connection closed during the handshake");
            return;
        }
    }
    if (state_ == Open || state_ == Closing) {
        if (!readFrames()) return;
        pump();
    }
    if (state_ == Closing && nowMs() - closingSince_ > 1000) {
        sock_.close();
        state_ = Closed;
        return;
    }
    if (peerClosed_ && state_ != Closed) {
        // the TCP connection ended without a close frame
        if (error_.empty()) error_ = "connection closed";
        sock_.close();
        state_ = Closed;
    }
}

bool WebSocket::send(const uint8_t* data, size_t n, bool binary) {
    if (state_ != Open) return false;
    frame(binary ? 0x2 : 0x1, data, n);
    pump();
    return true;
}

bool WebSocket::receive(std::vector<uint8_t>& out, bool* binary) {
    if (inboxHead_ >= inbox_.size()) {
        if (!inbox_.empty()) {
            inbox_.clear();
            inboxHead_ = 0;
        }
        return false;
    }
    out = std::move(inbox_[inboxHead_].first);
    if (binary) *binary = inbox_[inboxHead_].second;
    inboxHead_++;
    return true;
}

void WebSocket::close(uint16_t code, const char* reason) {
    if (state_ == Connecting || state_ == Handshake) {
        abort();
        return;
    }
    if (state_ != Open) return;
    std::vector<uint8_t> p;
    if (code) {
        p.push_back((uint8_t)(code >> 8));
        p.push_back((uint8_t)code);
        if (reason) p.insert(p.end(), reason, reason + strlen(reason));
    }
    frame(0x8, p.data(), p.size());
    state_ = Closing;
    closingSince_ = nowMs();
    pump();
}

// ---------------------------------------------------------------- WebSocket server

bool WebSocketServer::listen(const char* addr, uint16_t port, const char* path) {
    close();
    path_ = path ? path : "/";
    return sock_.listen(addr, port);
}

void WebSocketServer::update() {
    if (!sock_.isOpen()) return;
    TcpSocket s;
    uint32_t ip = 0;
    while (sock_.accept(s, &ip)) {
        auto* ws = new WebSocket();
        ws->acceptSocket(std::move(s), ip, path_);
        pending_.push_back(ws);
    }
    for (size_t i = 0; i < pending_.size();) {
        pending_[i]->update();
        if (pending_[i]->state() == WebSocket::Closed) {
            delete pending_[i];
            pending_.erase(pending_.begin() + (long)i);
        } else {
            i++;
        }
    }
}

WebSocket* WebSocketServer::accept() {
    for (size_t i = 0; i < pending_.size(); i++)
        if (pending_[i]->state() == WebSocket::Open) {
            WebSocket* ws = pending_[i];
            pending_.erase(pending_.begin() + (long)i);
            return ws;
        }
    return nullptr;
}

void WebSocketServer::close() {
    for (WebSocket* ws : pending_) delete ws;
    pending_.clear();
    sock_.close();
}

// ---------------------------------------------------------------- HTTP

bool HttpRequest::start(const char* method, const char* url, const HeaderList& headers, const uint8_t* body, size_t n) {
    abort();
    method_ = method && *method ? method : "GET";
    for (char& c : method_) c = (char)toupper((unsigned char)c);
    reqHeaders_ = headers;
    reqBody_.assign(body, body + n);
    redirects_ = 0;
    error_.clear();
    return begin(url ? url : "");
}

bool HttpRequest::begin(const std::string& url) {
    url_ = url;
    std::string scheme, host, path;
    uint16_t port = 80;
    if (!splitUrl(url, scheme, host, port, path)) {
        fail("invalid URL");
        return false;
    }
    if (scheme != "http" && scheme != "https") {
        fail("the URL scheme must be http:// or https://");
        return false;
    }
    sock_.close();
    if (!sock_.connect(host.c_str(), port, scheme == "https")) {
        fail(lastError());
        return false;
    }
    respHeaders_.clear();
    body_.clear();
    in_.clear();
    out_.clear();
    outAt_ = 0;
    status_ = 0;
    statusText_.clear();
    headDone_ = chunked_ = false;
    contentLength_ = -1;
    noBody_ = method_ == "HEAD";
    std::string req = method_ + " " + path + " HTTP/1.1\r\nHost: " + host + (port != defaultPort(scheme) ? ":" + std::to_string(port) : std::string()) + "\r\n";
    bool hasLength = false, hasAgent = false;
    for (const auto& kv : reqHeaders_) {
        std::string n = lower(kv.first);
        if (n == "host" || n == "connection" || n == "transfer-encoding") continue;
        if (n == "content-length") hasLength = true;
        if (n == "user-agent") hasAgent = true;
        req += kv.first + ": " + kv.second + "\r\n";
    }
    if (!hasAgent) req += "User-Agent: nxkit\r\n";
    if (!reqBody_.empty() && !hasLength) req += "Content-Length: " + std::to_string(reqBody_.size()) + "\r\n";
    req += "Connection: close\r\n\r\n";
    out_.assign(req.begin(), req.end());
    out_.insert(out_.end(), reqBody_.begin(), reqBody_.end());
    state_ = Connecting;
    return true;
}

void HttpRequest::fail(const char* why) {
    error_ = why ? why : "error";
    sock_.close();
    state_ = Failed;
}

void HttpRequest::abort() {
    sock_.close();
    if (state_ != Done && state_ != Failed) state_ = Idle;
}

std::string HttpRequest::header(const char* name) const { return headerOf(respHeaders_, name); }

bool HttpRequest::readHead() {
    size_t end = headEnd(in_);
    if (end == std::string::npos) return false;
    std::string head((const char*)in_.data(), end), first;
    in_.erase(in_.begin(), in_.begin() + (long)end);
    respHeaders_.clear();
    parseHeaders(head, first, respHeaders_);
    int st = 0, consumed = 0;
    sscanf(first.c_str(), "HTTP/%*d.%*d %d%n", &st, &consumed);
    status_ = st;
    statusText_ = consumed > 0 && (size_t)consumed < first.size() ? trim(first.substr((size_t)consumed)) : std::string();
    if (status_ >= 100 && status_ < 200) {  // interim response (100 Continue): wait for the real one
        status_ = 0;
        return readHead();
    }
    chunked_ = hasToken(header("transfer-encoding"), "chunked");
    std::string cl = header("content-length");
    contentLength_ = cl.empty() ? -1 : atoll(cl.c_str());
    if (status_ == 204 || status_ == 304) noBody_ = true;
    headDone_ = true;
    return true;
}

// true once the body is complete
bool HttpRequest::readBody(bool closed) {
    if (noBody_) return true;
    if (chunked_) {
        for (;;) {
            std::string s((const char*)in_.data(), in_.size());
            size_t e = s.find("\r\n");
            if (e == std::string::npos) return false;
            size_t size = strtoul(s.substr(0, e).c_str(), nullptr, 16);
            if (size == 0) return true;  // (trailers ignored)
            if (in_.size() < e + 2 + size + 2) return false;
            body_.insert(body_.end(), in_.begin() + (long)(e + 2), in_.begin() + (long)(e + 2 + size));
            in_.erase(in_.begin(), in_.begin() + (long)(e + 2 + size + 2));
        }
    }
    body_.insert(body_.end(), in_.begin(), in_.end());
    in_.clear();
    if (contentLength_ >= 0) {
        if ((int64_t)body_.size() >= contentLength_) {
            body_.resize((size_t)contentLength_);
            return true;
        }
        return false;
    }
    return closed;
}

void HttpRequest::update() {
    if (state_ == Idle || state_ == Done || state_ == Failed) return;
    if (state_ == Connecting) {
        int r = sock_.pollConnect();
        if (r < 0) {
            fail(lastError());
            return;
        }
        if (r == 0) return;
        state_ = Sending;
    }
    if (state_ == Sending) {
        while (outAt_ < out_.size()) {
            int n = sock_.send(out_.data() + outAt_, (int)(out_.size() - outAt_));
            if (n < 0) {
                fail(lastError());
                return;
            }
            if (n == 0) return;
            outAt_ += (size_t)n;
        }
        state_ = Receiving;
    }
    bool closed = false;
    uint8_t buf[8192];
    for (;;) {
        int n = sock_.recv(buf, sizeof buf);
        if (n < 0) {
            closed = true;
            break;
        }
        if (n == 0) break;
        in_.insert(in_.end(), buf, buf + n);
    }
    if (!headDone_ && !readHead()) {
        if (closed) fail("connection closed before the response");
        return;
    }
    if (!readBody(closed)) {
        if (closed) {
            if (chunked_ || contentLength_ >= 0) fail("connection closed before the end of the body");
        }
        return;
    }
    sock_.close();
    // redirects
    if ((status_ == 301 || status_ == 302 || status_ == 303 || status_ == 307 || status_ == 308) && !header("location").empty()) {
        if (++redirects_ > 10) {
            fail("too many redirects");
            return;
        }
        std::string loc = header("location");
        std::string scheme, host, path;
        uint16_t port = 80;
        splitUrl(url_, scheme, host, port, path);
        if (loc.find("://") == std::string::npos) {
            std::string origin = scheme + "://" + host + (port != defaultPort(scheme) ? ":" + std::to_string(port) : std::string());
            if (loc.compare(0, 2, "//") == 0) loc = scheme + ":" + loc;
            else if (!loc.empty() && loc[0] == '/') loc = origin + loc;
            else loc = origin + path.substr(0, path.rfind('/') + 1) + loc;
        }
        if (status_ == 303 || ((status_ == 301 || status_ == 302) && method_ == "POST")) {
            method_ = method_ == "HEAD" ? "HEAD" : "GET";
            reqBody_.clear();
            for (size_t i = 0; i < reqHeaders_.size();) {
                std::string n = lower(reqHeaders_[i].first);
                if (n == "content-length" || n == "content-type") reqHeaders_.erase(reqHeaders_.begin() + (long)i);
                else i++;
            }
        }
        // credentials don't follow to another origin (like browsers)
        std::string scheme2, host2, path2;
        uint16_t port2 = 80;
        if (splitUrl(loc, scheme2, host2, port2, path2) && (scheme2 != scheme || lower(host2) != lower(host) || port2 != port))
            for (size_t i = 0; i < reqHeaders_.size();) {
                std::string n = lower(reqHeaders_[i].first);
                if (n == "authorization" || n == "cookie" || n == "proxy-authorization") reqHeaders_.erase(reqHeaders_.begin() + (long)i);
                else i++;
            }
        begin(loc);
        return;
    }
    state_ = Done;
}

// ---------------------------------------------------------------- SHA-1 / base64

void sha1(const uint8_t* data, size_t n, uint8_t out[20]) {
    uint32_t h0 = 0x67452301, h1 = 0xEFCDAB89, h2 = 0x98BADCFE, h3 = 0x10325476, h4 = 0xC3D2E1F0;
    uint64_t bits = (uint64_t)n * 8;
    size_t total = ((n + 8) / 64 + 1) * 64;
    std::vector<uint8_t> m(total, 0);
    memcpy(m.data(), data, n);
    m[n] = 0x80;
    for (int i = 0; i < 8; i++) m[total - 1 - i] = (uint8_t)(bits >> (i * 8));
    auto rol = [](uint32_t x, int s) { return (x << s) | (x >> (32 - s)); };
    for (size_t blk = 0; blk < total; blk += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; i++) w[i] = (uint32_t)m[blk + i * 4] << 24 | (uint32_t)m[blk + i * 4 + 1] << 16 | (uint32_t)m[blk + i * 4 + 2] << 8 | m[blk + i * 4 + 3];
        for (int i = 16; i < 80; i++) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; i++) {
            uint32_t f, k;
            if (i < 20) f = (b & c) | (~b & d), k = 0x5A827999;
            else if (i < 40) f = b ^ c ^ d, k = 0x6ED9EBA1;
            else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8F1BBCDC;
            else f = b ^ c ^ d, k = 0xCA62C1D6;
            uint32_t t = rol(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = rol(b, 30);
            b = a;
            a = t;
        }
        h0 += a, h1 += b, h2 += c, h3 += d, h4 += e;
    }
    uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 4; j++) out[i * 4 + j] = (uint8_t)(hs[i] >> (24 - j * 8));
}

std::string base64(const uint8_t* data, size_t n) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string r;
    r.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)data[i] << 16 | (i + 1 < n ? (uint32_t)data[i + 1] << 8 : 0) | (i + 2 < n ? data[i + 2] : 0);
        r += T[v >> 18 & 63];
        r += T[v >> 12 & 63];
        r += i + 1 < n ? T[v >> 6 & 63] : '=';
        r += i + 2 < n ? T[v & 63] : '=';
    }
    return r;
}

}  // namespace net
}  // namespace nxk
