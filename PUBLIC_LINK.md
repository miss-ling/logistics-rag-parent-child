# Logistics Support Public Demo

Public customer URL:

https://organisms-netscape-counsel-douglas.trycloudflare.com

This is a temporary Cloudflare quick tunnel from the local machine. It remains
available only while the local frontend, backend, Python proxy, and Cloudflare
tunnel are running.

Local services used by the tunnel:

- Frontend: `http://127.0.0.1:5180`
- Backend: `http://127.0.0.1:8001`
- Public proxy: `http://127.0.0.1:8088`

The public proxy blocks `/agent.html` and `/api/support/agent/*`.
