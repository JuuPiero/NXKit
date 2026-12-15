// NXKit - networking on libnx's BSD sockets: non-blocking TCP / UDP sockets, WebSocket connections
// (RFC 6455 client + server: text / binary messages, fragments, ping / pong, close handshake; no extensions) and
// HTTP/1.1 requests (client). wss:// and https:// go through the console's ssl service: TLS 1.2 (1.3 from firmware
// 11.0.0), the server's certificate checked against the system's root certificates, the host name and the date.
//
// Nothing blocks and nothing runs on another thread: call `update()` of a WebSocket / WebSocketServer /
// HttpRequest once per frame, then read what arrived. IPv4 only. The socket service starts on first use.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace nxk {
namespace net {

// Starts the socket service (once; later calls return the first result). False = no network.
bool init();
// Last error of this module (a short English message).
const char* lastError();
// IPv4 of "1.2.3.4" or a host name (DNS), in host byte order.
bool resolve(const char* host, uint32_t& ip);
std::string ipString(uint32_t ip);
// This console's IPv4 on the local network (0 = unknown / offline).
uint32_t localIp();

class TcpSocket {
public:
    TcpSocket() = default;
    ~TcpSocket() { close(); }
    TcpSocket(const TcpSocket&) = delete;
    TcpSocket& operator=(const TcpSocket&) = delete;
    TcpSocket(TcpSocket&& o) noexcept : fd_(o.fd_), tls_(o.tls_), connecting_(o.connecting_) {
        o.fd_ = -1;
        o.tls_ = nullptr;
        o.connecting_ = false;
    }
    TcpSocket& operator=(TcpSocket&& o) noexcept;

    // Starts a non-blocking connection; pollConnect tells when it is done (with `tls`: after the TLS handshake with
    // `host`, whose certificate must be valid for that name).
    bool connect(const char* host, uint16_t port, bool tls = false);
    // 1 = connected, 0 = still connecting, -1 = failed (lastError).
    int pollConnect();
    // Listens on addr ("" / "0.0.0.0" = every interface); port 0 picks a free one.
    bool listen(const char* addr, uint16_t port, int backlog = 8);
    // A pending connection (false = none now).
    bool accept(TcpSocket& out, uint32_t* fromIp = nullptr);
    // Bytes sent (0 = would block), -1 = error / closed.
    int send(const uint8_t* p, int n);
    // Bytes received, 0 = nothing now, -1 = closed by the peer / error.
    int recv(uint8_t* p, int n);
    void close();
    bool isOpen() const { return fd_ >= 0; }
    uint16_t localPort() const;

private:
    struct Tls;
    int pollTls();

    int fd_ = -1;
    Tls* tls_ = nullptr;
    bool connecting_ = false;
};

class UdpSocket {
public:
    UdpSocket() = default;
    ~UdpSocket() { close(); }
    UdpSocket(const UdpSocket&) = delete;
    UdpSocket& operator=(const UdpSocket&) = delete;
    // Binds a non-blocking socket (port 0 = any free port).
    bool bind(const char* addr, uint16_t port);
    // false when the datagram can't be sent now.
    bool sendTo(uint32_t ip, uint16_t port, const uint8_t* p, int n);
    // Size of the next datagram (0 = none), -1 = error.
    int recvFrom(uint8_t* p, int n, uint32_t& ip, uint16_t& port);
    void close();
    bool isOpen() const { return fd_ >= 0; }
    uint16_t localPort() const;

private:
    int fd_ = -1;
};

class WebSocket {
public:
    enum State : uint8_t { Closed, Connecting, Handshake, Open, Closing };

    WebSocket() = default;
    ~WebSocket() { abort(); }
    WebSocket(const WebSocket&) = delete;
    WebSocket& operator=(const WebSocket&) = delete;

    // Client: "ws://host[:port][/path]", "wss://..." = over TLS.
    bool connect(const char* url);
    // Moves bytes both ways, runs the handshake, answers pings, times out closes. Once per frame.
    void update();
    State state() const { return state_; }
    bool isOpen() const { return state_ == Open; }
    // Queues one message (false when not open); the bytes are copied.
    bool send(const uint8_t* data, size_t n, bool binary = true);
    // The next complete message (false = none).
    bool receive(std::vector<uint8_t>& out, bool* binary = nullptr);
    // Starts the closing handshake (closed once the peer answers, or after a second).
    void close(uint16_t code = 1000, const char* reason = "");
    // Drops the connection at once.
    void abort();
    const std::string& error() const { return error_; }
    uint16_t closeCode() const { return closeCode_; }        // the peer's close code (0 = none)
    const std::string& closeReason() const { return closeReason_; }
    const std::string& path() const { return path_; }        // server side: the request path
    uint32_t peerIp() const { return peerIp_; }
    size_t pendingBytes() const { return out_.size() - outAt_; }

    // @internal WebSocketServer: runs the server handshake on an accepted socket (`expectPath` "" = any)
    void acceptSocket(TcpSocket&& s, uint32_t ip, const std::string& expectPath);

private:
    void fail(const char* why);
    void pump();
    bool handshakeClient();
    bool handshakeServer();
    bool readFrames();
    void frame(uint8_t opcode, const uint8_t* data, size_t n);

    TcpSocket sock_;
    std::string host_, path_, key_, expectPath_, error_, closeReason_;
    std::vector<uint8_t> out_, in_, partial_;
    std::vector<std::pair<std::vector<uint8_t>, bool>> inbox_;
    size_t outAt_ = 0, inboxHead_ = 0;
    double closingSince_ = 0;
    uint32_t peerIp_ = 0;
    uint16_t port_ = 0, closeCode_ = 0;
    State state_ = Closed;
    uint8_t partialOp_ = 0;
    bool server_ = false, peerClosed_ = false, tls_ = false;
};

class WebSocketServer {
public:
    ~WebSocketServer() { close(); }
    // path "/" = any request path is accepted.
    bool listen(const char* addr, uint16_t port, const char* path = "/");
    void update();
    // The next connection whose handshake completed (owned by the caller), or nullptr.
    WebSocket* accept();
    void close();
    bool isListening() const { return sock_.isOpen(); }
    uint16_t port() const { return sock_.localPort(); }

private:
    TcpSocket sock_;
    std::string path_;
    std::vector<WebSocket*> pending_;
};

// One HTTP/1.1 request: `start`, then `update()` once per frame until `finished()`. http:// or https://,
// `Connection: close`, bodies by Content-Length / chunked / until close, redirects followed (10 at most).
class HttpRequest {
public:
    enum State : uint8_t { Idle, Connecting, Sending, Receiving, Done, Failed };
    using HeaderList = std::vector<std::pair<std::string, std::string>>;

    HttpRequest() = default;
    ~HttpRequest() { abort(); }
    HttpRequest(const HttpRequest&) = delete;
    HttpRequest& operator=(const HttpRequest&) = delete;

    bool start(const char* method, const char* url, const HeaderList& headers, const uint8_t* body, size_t n);
    void update();
    void abort();
    State state() const { return state_; }
    bool finished() const { return state_ == Done || state_ == Failed; }
    int status() const { return status_; }
    const std::string& statusText() const { return statusText_; }
    const std::string& url() const { return url_; }  // the final URL (after redirects)
    bool redirected() const { return redirects_ > 0; }
    const HeaderList& headers() const { return respHeaders_; }  // names in lower case
    std::string header(const char* name) const;                 // "" = absent; several joined with ", "
    const std::vector<uint8_t>& body() const { return body_; }
    std::vector<uint8_t>& body() { return body_; }
    const std::string& error() const { return error_; }

private:
    bool begin(const std::string& url);
    void fail(const char* why);
    bool readHead();
    bool readBody(bool closed);

    TcpSocket sock_;
    HeaderList reqHeaders_, respHeaders_;
    std::string method_, url_, statusText_, error_;
    std::vector<uint8_t> reqBody_, out_, in_, body_;
    size_t outAt_ = 0;
    int64_t contentLength_ = -1;
    int status_ = 0, redirects_ = 0;
    State state_ = Idle;
    bool headDone_ = false, chunked_ = false, noBody_ = false;
};

void sha1(const uint8_t* data, size_t n, uint8_t out[20]);
std::string base64(const uint8_t* data, size_t n);

}  // namespace net
}  // namespace nxk
