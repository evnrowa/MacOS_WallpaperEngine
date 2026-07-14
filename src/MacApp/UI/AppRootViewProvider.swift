import SwiftUI

@objc(AppRootViewProvider)
@objcMembers
final class AppRootViewProvider: NSObject {
    private let controller: SceneAppController
    private let viewModel: AppViewModel
    private let hostingController: NSViewController

    init(controller: SceneAppController) {
        self.controller = controller
        self.viewModel = AppViewModel(controller: controller)
        let root = ContentView(model: viewModel)
        self.hostingController = NSHostingController(rootView: root)
        super.init()
    }

    func makeView() -> NSView {
        hostingController.view
    }

    func makeController() -> NSViewController {
        hostingController
    }

    /// Open the preferences/settings sheet on the SwiftUI root.  Called from
    /// the menu-bar "偏好设置" item; the caller is responsible for making the
    /// main window visible first so the sheet has a window to attach to.
    func presentPreferences() {
        viewModel.presentSettings()
    }
}
