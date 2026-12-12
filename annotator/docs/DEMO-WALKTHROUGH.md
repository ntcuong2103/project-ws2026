# Review app: illustrated demo walkthrough

[← Setup and launch instructions](../README.md#first-launch-try-the-bundled-demo) · [Week 13 lab](../../labs/week-13-pseudo-labeling-2/)

Use this guide after creating the bundled demo and starting the app. Open
<http://localhost:8000> (or your chosen forwarded port). Keep the server and SSH
tunnel running while you work.

These are screenshots of the running app with the bundled synthetic demo.
**Blue numbered labels, outlines, and the dark footer are guide markings**, not
controls in the app. Click an image to view it at full size if the text is small.
Your window size may change the layout.

The demo page contains three characters from top to bottom:

| Box ID | Character in the image | Original prediction | Original confidence |
| --- | --- | --- | --- |
| `0` (top) | 明 | 明 | `1.0` |
| `1` (middle) | 林 | 休 — deliberately wrong | `0.6` |
| `2` (bottom) | 字 | Empty — deliberately unlabeled | `0.0` |

## 1. Open the page

In the left sidebar, **① expand demo**, then **② click page-01**. You should
see the three characters and their boxes. The right panel asks you to select a box.

[![Step 1: numbered callouts identify the demo volume toggle and page-01 link in the sidebar.](images/01-open-page.png)](images/01-open-page.png)

## 2. Inspect a prediction

**① Click the middle character's box.** The right panel should say **Box #1**.
**② Compare the Character field with the image:** the prediction is **休**, while
the printed character is **林**. Box IDs start at zero, so Box #1 is the second box.

The selected box becomes purple. An orange dashed outline means the flag is below
`1`; a green outline means it equals `1`. These colors do not establish that a
human has reviewed the box: the top box was green before any review.
The header counts only exact flag `0` as unconfirmed, so its initial counts omit
the middle box's fractional score of `0.6`.

[![Step 2: the middle character is selected, and a callout points to its incorrect predicted label 休 in the Character field.](images/02-inspect-box.png)](images/02-inspect-box.png)

## 3. Correct and save the text

**① Replace the Character field with 林**, then press **Enter**. You can copy
`林` from this guide if you do not have a suitable input method. Moving focus
out of the field also saves the text.

Wait for **Saving…** to disappear if it appears. **② Confirm** is the next
separate action; saving a character does not automatically confirm it.

[![Step 3: the Character field now contains 林, with numbered markings showing where to save the text and then confirm it.](images/03-correct-label.png)](images/03-correct-label.png)

## 4. Confirm the reviewed label

**① Click Confirm.** The button becomes green and the selected box's flag becomes
`1`. **② The small purple dot beside page-01** indicates that the page has saved
edits. The selected box remains purple; click another box to see its green outline.

**Unconfirmed** sets the flag to `0`; it does not undo a character correction.
For real holdouts, maintain the separate completion ledger described in the
[review workflow](../README.md#review-the-week-13-holdout). Neither the green
button nor a page's edited dot is a complete review history.

[![Step 4: the Confirm button is green and the page-01 sidebar entry has a saved-edit dot.](images/04-confirm-review.png)](images/04-confirm-review.png)

## 5. Fill the blank prediction and check it survives reload

**① Select the bottom character, Box #2.** Its Character field is initially empty.
Enter **字**, press **Enter**, and click **Confirm**.

Reload the browser. Selection is cleared on reload, so click the bottom box again.
**② Check that the field still contains 字** and Confirm is green. You should now
have all three demo labels: **明 林 字**. The header shows three confirmed boxes
and zero unconfirmed boxes.

[![Step 5: after filling the blank label and reloading, Box #2 is selected with the saved character 字 and a green Confirm button.](images/05-check-saved-edit.png)](images/05-check-saved-edit.png)

Edits are stored on the server, not just in the browser. To inspect the saved page,
run this in a second server shell with the same path export:

```bash
cat "$ANNOTATOR_LABELS_EDITED_ROOT/demo/page-01.txt"
```

The corrected rows begin with **林** and **字**. Original inputs under
`$ANNOTATOR_LABELS_ROOT` are unchanged. Restarting the backend with the same three
paths also restores these edits; do not regenerate the demo to reopen it.

## 6. Find the corrected character in the gallery

**① Open Gallery** in the left sidebar. Initially it shows three crops.
**② Keep Status set to Any** and enter **林** in the Character filter. One crop
should remain, showing the corrected label. Clear the field to see all three again.

**③ Click ↗ on a crop** to jump back to its page with that box selected. In the
gallery, **✓** confirms a crop, **✗** marks it unconfirmed, and changing its text
saves on Enter or when focus leaves the field.

[![Step 6: Gallery is filtered to 林 with Status Any; numbered markings identify navigation, the character filter, and the crop's jump-to-page arrow.](images/06-gallery-filter.png)](images/06-gallery-filter.png)

The gallery's **Unconfirmed** filter selects exact flag `0`, so it omits fractional
scores such as `0.6`. Use **Any** when checking the full sample. After completing
this walkthrough, all three demo boxes have flag `1`; choosing Unconfirmed then
correctly shows no crops.

## Keyboard shortcuts and next steps

In page view, select a box first. Shortcuts work when focus is outside a text field:

| Key | Action |
| --- | --- |
| `E` | Focus and select the character text for editing |
| `Enter` while editing | Leave the field and save its text |
| `1` / `0` | Confirm / mark unconfirmed |
| Arrow keys or `Tab` | Select the next/previous box (arrows) or next box (`Tab`) |

When finished, stop the backend with **Ctrl+C**. If you used an interactive Slurm
allocation, run **exit** to release it; close the SSH tunnel with **Ctrl+C** too.

For actual project pages, return to [Prepare your own inputs](../README.md#prepare-your-own-inputs)
and follow the [Week 13 holdout workflow](../README.md#review-the-week-13-holdout).
Keep original confidence scores, review completion, and verified characters separate.
