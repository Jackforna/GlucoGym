# GlucoGym for iPhone

A native SwiftUI app with the same features as `monitor.html`, without a server:

- **Glucose**: current value and trend from LibreLinkUp, 12-hour chart (target band 70–180, lines at 70 and 250), meals and boluses on the chart. Tap a meal (on the chart or in the list) to open it.
- **Meal**: macros, standard bolus calculator (carbs / carb ratio + correction − insulin on board, rounded down to 0.5 U), save the meal and the insulin taken to the log.
- **Meal edit**: all values of a meal and its boluses; save or go back without changes; add, edit or delete boluses.
- **Alarms**: urgent low, low, high, falling/rising fast, signal loss, repeat, snooze, test, history.
- **Settings**: LibreLinkUp account (kept in the Keychain), demo data, bolus settings, export/import of the log as `events.csv` (same format as `data/events.csv`).

Requires iOS 17 and Xcode 15 or newer.

## Build and install

1. Xcode → **File › New › Project… › iOS › App**.
   Product Name `GlucoGym`, Interface **SwiftUI**, Language **Swift**, Storage **None**, no tests.
2. Delete the `ContentView.swift` and `GlucoGymApp.swift` that Xcode created (Move to Trash).
3. Drag all the `.swift` files of `ios/GlucoGym/` into the project's `GlucoGym` folder in Xcode
   (tick **Copy items if needed** and the `GlucoGym` target).
4. Target `GlucoGym` → **General** → Minimum Deployments: **iOS 17.0**.
5. Target → **Signing & Capabilities**:
   - Team: your Apple ID (Xcode › Settings › Accounts to add it). Change the Bundle Identifier if Xcode says it is taken (e.g. `com.yourname.glucogym`).
   - **+ Capability › Background Modes** → tick **Background fetch**.
   - Optional: **+ Capability › Time Sensitive Notifications**, so alarms get through Focus modes.
6. Target → **Info** → add the key **Permitted background task scheduler identifiers** (an array) with one item: `com.glucogym.refresh`.
7. Connect the iPhone with the cable, choose it as run destination, press **Run** (⌘R).
   On the iPhone: Settings › Privacy & Security › **Developer Mode** on (the phone restarts), then Settings › General › VPN & Device Management → trust your developer certificate.

With a free Apple ID the app expires after 7 days: connect the phone and press Run again. A paid developer account lasts a year.

## First start

- Allow notifications.
- Settings → LibreLinkUp email and password → **Save and connect** (or turn on **Demo data** to try it).
- Settings → carb ratio, ISF and target.
- Settings → **Import events.csv** to bring in the log you already have (AirDrop it to the iPhone or put it in iCloud Drive first).

## Limits

- iOS runs apps in the background only now and then (every 15–30 minutes at best, not guaranteed). Alarms are reliable only while the app is open: keep the LibreLink alarms on.
- LibreLinkUp is used through unofficial endpoints, the same used by Nightscout and other open-source tools; Abbott can change them.
- The PPO agent is not in the app yet (it needs a Core ML export of the policy): the app uses the standard calculator.
- Study project, not a medical device: always check the dose yourself.
