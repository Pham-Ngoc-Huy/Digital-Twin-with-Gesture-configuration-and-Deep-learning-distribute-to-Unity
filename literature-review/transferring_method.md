# Transferring Method

## Type of Transferring

|             | Socket (UDP / TCP / WebSocket)                             | API (REST / HTTP / gRPC)                                   | Webhook                                                                |
| ----------- | ---------------------------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------------------------- |
| Who starts? | Either side once connected (UDP just fires)                | Client asks server ("pull")                                | Server calls client URL when an event happens ("push")                 |
| Connection  | Raw transport; persistent (TCP/WS) or connectionless (UDP) | Request → Response, then done                              | One-shot HTTP `POST` triggered by an event                             |
| Latency     | Lowest (~sub-ms on localhost, tiny headers)                | Medium (HTTP overhead per call)                            | Medium–High (HTTP + event dispatch)                                    |
| Data rate   | Continuous streaming (30–1000+ Hz)                         | On-demand calls                                            | Occasional discrete events                                             |
| Reliability | UDP: none (latest wins) · TCP: guaranteed                  | Guaranteed (HTTP status codes)                             | Usually retried on failure                                             |
| Best for    | Real-time motion, games, robot control, digital twins      | CRUD, database queries, starting/stopping jobs, model info | Notifications ("training finished", "gesture session saved", payments) |
