import SwiftUI
import UniformTypeIdentifiers

struct SettingsView: View {
    @Environment(GlucoseStore.self) private var store
    @Environment(EventLog.self) private var log
    @AppStorage("demo_mode") private var demoMode = false
    @AppStorage("carb_ratio") private var carbRatio = 0.0
    @AppStorage("isf") private var isf = 0.0
    @AppStorage("target") private var target = 110.0

    @State private var email = Keychain.get("llu_email") ?? ""
    @State private var password = Keychain.get("llu_password") ?? ""
    @State private var accountMessage: String?
    @State private var importing = false
    @State private var importMessage: String?

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Email", text: $email)
                        .textContentType(.username)
                        .keyboardType(.emailAddress)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    SecureField("Password", text: $password)
                        .textContentType(.password)
                    Button("Save and connect") {
                        hideKeyboard()
                        Keychain.set(email.trimmingCharacters(in: .whitespaces), for: "llu_email")
                        Keychain.set(password, for: "llu_password")
                        UserDefaults.standard.removeObject(forKey: "llu_region")
                        demoMode = false
                        Task { await reconnect() }
                    }
                    .disabled(email.isEmpty || password.isEmpty)
                    if let accountMessage {
                        Text(accountMessage).font(.footnote)
                    }
                } header: {
                    Text("LibreLinkUp account")
                } footer: {
                    Text("The account that follows your sensor in the LibreLinkUp app. Email and password stay in the iPhone Keychain.")
                }

                Section {
                    Toggle("Demo data", isOn: $demoMode)
                        .onChange(of: demoMode) {
                            Task { await reconnect() }
                        }
                } footer: {
                    Text("A simulated day, to try the app without an account.")
                }

                Section {
                    NumberField(label: "Carb ratio", unit: "g/U", value: positive($carbRatio))
                    NumberField(label: "Sensitivity (ISF)", unit: "mg/dL", value: positive($isf))
                    NumberField(label: "Target", unit: "mg/dL", value: positive($target))
                } header: {
                    Text("Bolus calculator")
                } footer: {
                    Text("Carb ratio: grams of carbs covered by 1 U. ISF: how many mg/dL 1 U lowers. Use the values agreed with your diabetes team.")
                }

                Section {
                    ShareLink(item: log.exportFile()) {
                        Label("Export log (events.csv)", systemImage: "square.and.arrow.up")
                    }
                    Button {
                        importing = true
                    } label: {
                        Label("Import events.csv", systemImage: "square.and.arrow.down")
                    }
                    if let importMessage {
                        Text(importMessage).font(.footnote)
                    }
                } header: {
                    Text("Meal log · \(log.events.count) events")
                } footer: {
                    Text("Same format as data/events.csv: export it to the Mac (AirDrop or Files) for dataset.py, or import the one you already have. Events already in the log are skipped.")
                }

                Section {
                    Text("GlucoGym is a study project, not a medical device. Insulin advice is only a suggestion: always check it yourself. LibreLinkUp is used through unofficial endpoints that can stop working.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Settings")
            .fileImporter(isPresented: $importing, allowedContentTypes: [.commaSeparatedText, .plainText]) { result in
                importMessage = importFile(result)
            }
            .toolbar {
                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button("Done") { hideKeyboard() }
                }
            }
        }
    }

    /// The stored settings use 0 for "not set"; the field shows it empty
    private func positive(_ value: Binding<Double>) -> Binding<Double?> {
        Binding(get: { value.wrappedValue > 0 ? value.wrappedValue : nil },
                set: { value.wrappedValue = max(0, $0 ?? 0) })
    }

    private func reconnect() async {
        store.resetConnection()
        await store.refresh()
        accountMessage = store.lastError ?? (store.current != nil ? "Connected." : nil)
    }

    private func importFile(_ result: Result<URL, Error>) -> String {
        guard case .success(let url) = result else { return "Import cancelled." }
        let access = url.startAccessingSecurityScopedResource()
        defer {
            if access { url.stopAccessingSecurityScopedResource() }
        }
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            return "Cannot read the file."
        }
        let added = log.importCSV(text)
        return "Imported \(added) new events."
    }
}
