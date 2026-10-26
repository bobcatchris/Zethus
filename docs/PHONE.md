# Phone companion: the studio on a phone, over your own network

`npm run dev:lan` (in `frontend/`) serves the studio to phones on the same network. It is opt-in.
`npm run dev` is unchanged and still listens on this PC only.

## Use it

1. Start the gateway as usual, then in `frontend/` run `npm run dev:lan`. Stop a running `npm run dev`
   first: both use port 31101.
2. The terminal prints one link per network adapter:

   ```
   Phone companion (LAN mode)
   ->  http://10.0.0.15:31101/?key=Xk3...   (Ethernet)
   ->  http://100.106.38.75:31101/?key=Xk3...   (Tailscale)
   ```

   Open one on the phone. The first visit sets a cookie and removes the key from the address; the phone
   stays signed in for 30 days. This PC needs no key.
3. **Add a photo** (the button on the empty stage, or the picture button beside the model chip) opens the
   phone's camera and gallery sheet. The photo lands in the session as a still. **Animate to Video**,
   **Inpaint** and **Upscale** work on it exactly as on the desktop, and the clip streams back to the phone.

The phone drives the same gateway as the desktop: one job at a time, the same memory profile, nothing
about the GPU changes.

## The access key

Anything that does not come from this PC (pages, API calls, the live socket, rendered files) needs the key.

- The key is created on the first run and saved to `Temp/lan-key.txt` (gitignored), so a link saved on a
  phone survives a restart of the dev server. Delete the file to rotate it; every phone then needs the new link.
- `ZETHUS_LAN_KEY=<8+ characters of A-Z a-z 0-9 - _ . ~>` sets your own.
- The key and the cookie travel over plain HTTP. Anyone who can read the traffic on your Wi-Fi could take
  them, so use it on a network you trust. There is no TLS in this mode.
- A request that reaches this PC through a tunnel or proxy (it carries `X-Forwarded-For` / `Forwarded`)
  is treated as a stranger even though its peer address is loopback.
- The dev server only accepts IP addresses and this PC's own name as the `Host`, which keeps DNS-rebinding
  pages out. Other names get a 403.

## Windows Firewall

The first `dev:lan` run makes Windows ask whether Node.js may accept connections. Allow it on **private**
networks. Or add the rule yourself (elevated PowerShell), limited to the private profile:

```powershell
New-NetFirewallRule -DisplayName "Zethus phone companion" -Direction Inbound -Protocol TCP -LocalPort 31101 -Profile Private -Action Allow
```

If the phone still cannot connect: same Wi-Fi as the PC? Router "client isolation" off? Is the address in the
link the one on the phone's network (the printed list skips virtual adapters such as WSL, VMware and Hyper-V)?

## What changes on a small screen

- Under 640 px wide the layout tightens: compact header (the full hardware readout is one tap away in the
  flyout, and a shared-memory spill still turns the pill red), narrower margins, chips on their own row.
- Touch pointers get larger targets and 16 px text in fields (so iOS does not zoom when a field is focused).
- A landscape phone puts the stage on the left and the composer on the right.
- The Inpaint editor fills the screen. One finger paints, **two fingers pinch and move the picture**, and a
  second finger landing drops the stroke the first had begun. The hand tool moves the picture with one finger.
- The page never scrolls or bounces, so a pull-down does not reload it and lose the session.

## Photos

PNG, JPEG and WebP are accepted. iOS hands HEIC photos over as JPEG; a phone that hands over HEIC as-is is
told "not a PNG, JPEG or WebP picture". Phones store portrait shots sideways with an orientation tag; the
browser shows them upright and the engine now applies the same tag, so the clip is not animated sideways.

## Checks

```
node tools/ops/probe_lan_gate.mjs            # the gate, over a real socket from a non-loopback address
node tools/ops/probe_mask_ops.mjs            # includes the two-finger zoom and pan maths
python tools/ops/probe_upscale_plumbing.py   # includes EXIF orientation 1, 3, 6 and 8
```

## Not covered

The layout, the gate and the touch gestures were checked in a desktop browser with phone emulation, through
the PC's own LAN address, with synthetic touch events. They have not been run on a physical phone: Safari on
iOS, the Windows Firewall prompt and a packet from another device are untested. Adding the page to the home
screen is not supported (a home-screen app does not share the browser's cookie).
