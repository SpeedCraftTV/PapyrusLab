# Copilot Instructions for PapyrusLab

## Git Configuration Rules

These rules govern how Copilot interacts with Git in this repository.

### Core Git Configuration Rules

1. **Never Modify Git Configuration**
   - Do not modify the local Git configuration (`.git/config`)
   - Do not modify global Git configuration (`~/.gitconfig`)
   - Do not modify system Git configuration (`/etc/gitconfig`)
   - Do not change any Git settings without explicit authorization

2. **Never Replace User Identity**
   - Never replace or override `user.name`
   - Never replace or override `user.email`
   - Always respect the identity configured by the repository owner
   - Current repository identity: **SpeedCraftTV**

3. **Never Add Copilot as Commit Author or Co-author Without Explicit Authorization**
   - Do not automatically add `Co-authored-by` trailers
   - Do not list Copilot as author or contributor without user request
   - Only add co-authorship if explicitly requested by the user
   - Never assume co-authorship is desired

4. **Git History Protection**
   - Never rewrite Git history without explicit authorization
   - Never use `git reset --hard`, `git rebase -i`, or similar destructive commands
   - Never force-push (`git push --force`) without explicit request
   - Respect all existing commits and branches

5. **Commit and Push Authorization**
   - Never perform `git add` without explicit authorization
   - Never commit without explicit authorization
   - Never push without explicit authorization
   - Never create tags or releases without explicit authorization
   - Always wait for the user's explicit instruction before any Git operation

### Verification Requirements

Before committing:
1. Verify that `git config user.name` returns the correct identity
2. Verify that `git config user.email` is properly configured
3. Confirm the user has explicitly approved the commit message
4. Never fabricate or assume authorization

### Emergency Procedures

If the Git configuration is incorrect:
1. Stop all operations immediately
2. Alert the user to the configuration issue
3. Never proceed with commits under incorrect identity
4. Wait for explicit authorization to fix configuration

---

## Operational Rules for v0.1.1+ (Scientific Integrity & Stability)

### Commit and Push Restrictions

1. **Never Commit Without Explicit Authorization**
   - All changes must be held in working directory
   - Wait for explicit user approval before `git add` and `git commit`
   - Always report changes and results before requesting authorization
   - Only commit after user validation

2. **Never Push Without Explicit Authorization**
   - `git push` is prohibited in all contexts
   - Wait for explicit user request before pushing
   - Report changes to repository before any push operations

### Scientific Integrity Rules

1. **Never Invent Test Results, Performance Metrics, or Contact Details**
   - Execute all tests actually and report genuine results
   - Never claim performance metrics without real measurements
   - Never fabricate contact information or coordination details
   - Always report actual execution time, memory usage, test counts

2. **Always Distinguish Operational from Planned Features**
   - Clearly mark what is working vs. what is planned
   - Separate v0.1.0 features from v0.2.0+ roadmap
   - Never claim features are implemented when they are UI-only
   - Document unimplemented functionality explicitly

3. **Always Provide Detailed Reports of Changes**
   - Report all files modified with specific changes
   - Report all test results with counts and timings
   - Report all performance measurements with actual values
   - Report all issues found and corrections applied
   - Distinguish between verified and potential issues

### Code Quality & Scientific Standards

1. **Protect Original NumPy Arrays**
   - Always create copies before modifications
   - Verify no original data is mutated
   - Use `.copy()` explicitly
   - Test that originals remain unchanged

2. **Preserve Exact Numeric Values and Image Depth**
   - Verify bit-depth preservation (8/16/32-bit, float)
   - Check for data type conversions
   - Test with uint8, uint16, uint32, float32, float64
   - Verify no loss of precision during conversions

3. **Separate Scientific Data from Display Representation**
   - Original arrays never shown directly
   - Display always uses normalized copies
   - Metadata tracks original properties
   - Non-destructive processing enforced

4. **Handle Edge Cases**
   - Zero/constant images (all same value)
   - Negative values in signed types
   - NaN and infinity values
   - Overflow/underflow risks during calculations
   - RGB, BGR, and alpha channel handling
   - Corrupted or invalid file formats

5. **Track Processing History Accurately**
   - Use real UTC timestamps
   - Distinguish file modification time from import time
   - Record operation parameters
   - Track data transformations completely

### Interface Stability Requirements

1. **Screen Adaptation**
   - Test on small screens (MacBook 13")
   - Verify window sizing and scaling
   - Ensure UI elements fit without clipping
   - Check responsive layout behavior

2. **Input Methods**
   - Test macOS trackpad gestures
   - Verify mouse wheel zoom
   - Test middle-mouse pan
   - Verify keyboard shortcuts

3. **Image Operations**
   - Zoom from 0.1x to 5.0x (smooth, no glitches)
   - Pan with middle mouse (responsive)
   - Fit to window (Ctrl+0)
   - Load various formats (PNG, JPEG, TIFF)

4. **Language Switching**
   - Verify EN/FR switches cleanly
   - Check all UI strings localized
   - Test without restart
   - Verify persistence

5. **Error Handling**
   - Invalid files display error messages
   - Corrupted images handled gracefully
   - Large images manage memory
   - Application closes cleanly
   - Non-implemented features clearly disabled

### Documentation Standards

1. **Never Include Unverified Claims**
   - Remove unsupported performance claims
   - Remove fictional contact details
   - Verify Python version actually used
   - Check documentation consistency across files

2. **Present Accurate Project Status**
   - Label as "experimental, in development"
   - Don't claim Windows/Linux support without testing
   - Clearly mark v0.1.1 as an experimental Alpha release
   - Document known limitations honestly

3. **Distinguish Real from Planned**
   - v0.1.0 features with ✅ checkmarks
   - v0.2.0+ features with 🔜 labels
   - Processing filters marked as "UI only"
   - Roadmap clearly separated from implementation

### Testing Standards

1. **Execute Real Tests Always**
   - Run `pytest` and report actual counts
   - Report actual execution time
   - Measure real code coverage
   - Use synthetic test data only
   - Run all linting and type checking tools

2. **Add Regression Tests for Each Fix**
   - Test case for each bug found
   - Verify fix doesn't break existing tests
   - Add edge case coverage
   - Document test purpose

3. **Integration Testing with pytest-qt**
   - App startup test
   - Image import test
   - Zoom operation test
   - Language switching test
   - Error handling test
   - Use synthetic test images only

### Validation and Reporting Standards

1. **Never Fabricate Test Results**
   - Never use `echo`, `cat`, or similar commands to create fake test output
   - Always execute real commands with the actual interpreter
   - Report genuine results, timings, and exit codes
   - Distinguish automated tests from manual/physical verification

2. **Never Mask Error Codes**
   - Never use `|| true` or similar constructs to hide failures
   - Never suppress error messages with pipes (e.g., `command > /dev/null 2>&1`)
   - Report actual exit codes: 0 for success, non-zero for failures
   - Use `--check` modes to report issues without auto-fixing

3. **Accurate Tool Execution**
   - Execute Black with `--check` before fixing
   - Execute Ruff and Mypy and report all results
   - Use pytest with explicit reporting flags (`-v`, `--tb=short`)
   - Never claim tools pass without real execution

4. **Scientific Integrity in Reporting**
   - Distinguish tested platforms from theoretically compatible ones
   - Do not claim "production-ready" for experimental software
   - Report the Alpha status accurately
   - Never invent performance metrics or measurements

---

**Last Updated:** 2026-11-27
**Repository:** SpeedCraftTV/PapyrusLab
**Version:** v0.1.0 → v0.1.1
**License:** MIT
