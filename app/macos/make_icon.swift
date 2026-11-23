// Draws the TA-WSP app icon (1024 px PNG): a loss curve with one jump edit that stays below the no-edit path,
// which is the study's question ("do weight edits survive learning?"). Used by scripts/make_app.sh.
import Cocoa
import Foundation

let size = 1024
let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "icon.png"
let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size, bitsPerSample: 8,
                           samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                           bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
let ctx = NSGraphicsContext.current!.cgContext

func rgb(_ hex: Int, _ a: CGFloat = 1) -> NSColor {
    NSColor(srgbRed: CGFloat((hex >> 16) & 255) / 255, green: CGFloat((hex >> 8) & 255) / 255,
            blue: CGFloat(hex & 255) / 255, alpha: a)
}

// Tile: the macOS icon grid (824 px rounded square, centred), with a soft shadow.
let tile = NSRect(x: 100, y: 100, width: 824, height: 824)
let shape = NSBezierPath(roundedRect: tile, xRadius: 186, yRadius: 186)
NSGraphicsContext.saveGraphicsState()
let shadow = NSShadow()
shadow.shadowColor = NSColor.black.withAlphaComponent(0.35)
shadow.shadowOffset = NSSize(width: 0, height: -10)
shadow.shadowBlurRadius = 24
shadow.set()
rgb(0x0A0E1C).setFill()
shape.fill()
NSGraphicsContext.restoreGraphicsState()

NSGraphicsContext.saveGraphicsState()
shape.addClip()
NSGradient(starting: rgb(0x1C2246), ending: rgb(0x0A0E1C))!.draw(in: tile, angle: -90)
NSGradient(colors: [rgb(0x8B5CF6, 0.42), rgb(0x8B5CF6, 0)])!
    .draw(fromCenter: NSPoint(x: 230, y: 860), radius: 0, toCenter: NSPoint(x: 230, y: 860), radius: 560, options: [])
NSGradient(colors: [rgb(0xD946EF, 0.16), rgb(0xD946EF, 0)])!
    .draw(fromCenter: NSPoint(x: 900, y: 160), radius: 0, toCenter: NSPoint(x: 900, y: 160), radius: 420, options: [])

// Faint chart grid.
rgb(0xFFFFFF, 0.06).setStroke()
for y in stride(from: 300.0, through: 740.0, by: 110.0) {
    let g = NSBezierPath()
    g.move(to: NSPoint(x: 190, y: y))
    g.line(to: NSPoint(x: 834, y: y))
    g.lineWidth = 5
    g.stroke()
}

// Loss curves: x in [0, 1] across the tile, y from a decaying exponential.
let x0 = 200.0, x1 = 824.0, yLow = 270.0, yHigh = 770.0
func f(_ u: Double) -> Double { 0.10 + 0.86 * exp(-3.4 * u) }
func pt(_ u: Double, _ v: Double) -> NSPoint { NSPoint(x: x0 + (x1 - x0) * u, y: yLow + (yHigh - yLow) * v) }
let u0 = 0.40, drop = 0.17
func edited(_ u: Double) -> Double { f(u) - drop * (0.55 + 0.45 * exp(-2.5 * (u - u0))) }

let baseline = NSBezierPath()  // what training does without the edit
baseline.move(to: pt(u0, f(u0)))
for i in 1...60 { let u = u0 + (1 - u0) * Double(i) / 60; baseline.line(to: pt(u, f(u))) }
baseline.lineWidth = 20
baseline.lineCapStyle = .round
baseline.setLineDash([2, 44], count: 2, phase: 0)
rgb(0xFFFFFF, 0.38).setStroke()
baseline.stroke()

let curve = NSBezierPath()  // training with the jump edit at u0, which keeps most of its gain
curve.move(to: pt(0, f(0)))
for i in 1...60 { let u = u0 * Double(i) / 60; curve.line(to: pt(u, f(u))) }
curve.line(to: pt(u0, edited(u0)))
for i in 1...60 { let u = u0 + (1 - u0) * Double(i) / 60; curve.line(to: pt(u, edited(u))) }
curve.lineWidth = 46
curve.lineCapStyle = .round
curve.lineJoinStyle = .round
NSGraphicsContext.saveGraphicsState()
let glow = NSShadow()
glow.shadowColor = rgb(0x8B5CF6, 0.9)
glow.shadowBlurRadius = 36
glow.set()
rgb(0xE4DBFF).setStroke()
curve.stroke()
NSGraphicsContext.restoreGraphicsState()

// The edit: a bright dot where the jump lands.
let c = pt(u0, edited(u0))
NSGraphicsContext.saveGraphicsState()
let dotGlow = NSShadow()
dotGlow.shadowColor = rgb(0xFBBF24, 0.85)
dotGlow.shadowBlurRadius = 40
dotGlow.set()
rgb(0xFBBF24).setFill()
NSBezierPath(ovalIn: NSRect(x: c.x - 44, y: c.y - 44, width: 88, height: 88)).fill()
NSGraphicsContext.restoreGraphicsState()
rgb(0x0A0E1C).setFill()
NSBezierPath(ovalIn: NSRect(x: c.x - 17, y: c.y - 17, width: 34, height: 34)).fill()
NSGraphicsContext.restoreGraphicsState()

NSGraphicsContext.current = nil
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: out))
_ = ctx
