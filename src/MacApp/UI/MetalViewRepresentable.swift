import SwiftUI

struct MetalViewRepresentable: NSViewRepresentable {
    let controller: SceneAppController

    func makeNSView(context: Context) -> MetalView {
        let view = MetalView(frame: .zero)
        controller.bindMetalLayer(view.metalLayer, inHostView: view)
        view.drawableSizeChangedHandler = { size in
            controller.drawableSizeChanged(withWidth: Int(size.width), height: Int(size.height))
        }
        // Feed mouse position through to the scene runtime so parallax
        // and pointer-driven effects respond to user movement.
        view.mouseNormalizedHandler = { pt in
            controller.setWallpaperMouseNormalizedX(Double(pt.x), y: Double(pt.y))
        }
        view.mouseClickHandler = { pt in
            controller.setWallpaperClickNormalizedX(Double(pt.x), y: Double(pt.y))
        }
        view.mouseButtonHandler = { pt, pressed in
            controller.setWallpaperPointerDown(pressed, normalizedX: Double(pt.x), y: Double(pt.y))
        }
        return view
    }

    func updateNSView(_ nsView: MetalView, context: Context) {
        controller.bindMetalLayer(nsView.metalLayer, inHostView: nsView)
    }
}
