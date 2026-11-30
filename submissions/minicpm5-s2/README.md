# MiniCPM5-2B S2 FlagGems submissions

This directory contains the FlagGems changes for nine FlagOS S2 Track 2
submissions. The paired vllm-plugin-FL checkout provides the plugin changes and
the reconstruction command. Both checkouts carry the same
[source manifest](sources.json), which records the public PRs, authors, pinned
revisions, application bases, and SHA-256 hashes for both sets of patches.

Each patch applies to the base listed in the manifest. The patches document
separate team implementations of shared operators, including vendor GEMM,
indexing, and sampling. Select one team and one platform with the paired plugin
reconstruction command. The patches have no effect on normal FlagGems imports.

DPXFLY and EchoStone use the dedicated FlagGems PRs #10557 and #10577. XLANG2026
uses its common and platform overlays. j2026113 uses an installed-package
overlay for each platform. Its patch restores those files in their original
submission layout for the team's hash-checked reconstruction tool.
