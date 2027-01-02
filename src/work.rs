//! Deterministic counts of the work the library's passes do, for the tests
//! that pin how that work grows with a page: a count is the same on any
//! machine, in any build, under any load, where a time is not.
//!
//! The counts are kept per thread and only in test builds and under the
//! `test-support` feature; elsewhere `add` compiles to nothing.

/// A kind of work counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum Work {
    /// Numbers read of stitching functions to find where they jump.
    BreakpointNumbers,
    /// CMaps of composite fonts' encodings decoded and parsed.
    EncodingCMapReads,
    /// Name-tree entries read to resolve named destinations.
    NameTreeEntries,
    /// Characters read by the per-step bookkeeping of joining a line's runs.
    MergeChars,
    /// Rules examined by ruled-table detection's per-cell and per-rule tests.
    RuleEdges,
    /// Table member runs and cell boxes examined to tell which table holds a
    /// span, and rows searched by the orphan check.
    TableMembers,
    /// Annotation regions examined for the runs of a page.
    RegionTests,
    /// Page runs examined to place form-field values.
    FieldCandidates,
    /// Pairs of blocks examined by block ordering.
    BlockPairs,
    /// Row members a run is measured against in row snapping.
    SnapMembers,
    /// Characters of a paragraph read to strip its markup for the HTML
    /// converter's line tests.
    ParagraphChars,
    /// Strings made for colour operators: a colour space's name copied, or a
    /// Default* space's cache key built.
    ColourStrings,
    /// ExtGState dictionaries parsed in full (every entry, the dash array
    /// included).
    ExtGStateParses,
    /// Text runs gathered as the boxes a form field's value is read beside.
    WidgetLabelRuns,
    /// The resources' `/Font` dictionary scanned for the name of a font a
    /// graphics state sets.
    FontResourceScans,
    /// Runs read to tell whether a blank strip parts two columns.
    SeparatorRuns,
    /// Text centres read to tell whether a drawn rule or figure stands
    /// under text.
    ObstacleCentres,
    /// Groups of vertical rules a rule is compared with, to group the column
    /// dividers by their extent.
    DividerGroups,
    /// Runs of the tests of whether a page's columns are a table's
    /// (`multicol_signal_is_tabular`, `two_column_starts_outside_tables`).
    TableColumnTests,
    /// Obstacles the column search reads to pivot a candidate and to split
    /// it.
    CoverObstacleReads,
    /// Boxes the column search examines: with an index, not one whose answer
    /// it still has.
    CoverCandidates,
    /// Path points transformed to page space to bound a possible clip.
    ClipPointTransforms,
    /// Marked-content keys whose drawn text is gathered for the test of a
    /// structure element's /ActualText.
    GlyphTextInserts,
    /// Rows gathered as candidates for a run while snapping baselines to
    /// rows.
    RowsGathered,
    /// Bytes reserved to read a document's cross-reference section and the
    /// tail that points to it.
    XrefBufferBytes,
    /// Sort keys built to order the marked content a structure tree does not
    /// reference.
    McidSortKeys,
    /// Structure trees parsed from a document's catalog.
    StructureTreeParses,
    /// Runs copied to remember the previous run while structure-order text
    /// is assembled.
    PrevSpanCopies,
    /// Runs' fields walked to key the page's row memo.
    MemoRunWalks,
    /// Walks over a page's structure content (the items its structure tree
    /// places on the page) to annotate its runs for Markdown and HTML.
    StructContentWalks,
    /// Walks of a page's /Annots array.
    AnnotsWalks,
    /// Content operators collected into a list before they are run.
    OperatorsCollected,
    /// TrueType/OpenType font programs parsed for their tables.
    FontProgramParses,
    /// Passes of the LZW decoder over a stream (one per code-size switch
    /// tried).
    LzwPasses,
    /// Line buffers made to read an object's lines from the file.
    ObjectLineBuffers,
    /// Patterns compiled to clean up a page's plain text.
    PlainTextPatterns,
    /// Runs whose glyphs were listed to compare them with the runs on their
    /// line drawn over them.
    GlyphListsBuilt,
    /// Table cells whose text was gathered into the lines it is written on.
    CellLineGathers,
    /// Runs copied to put a page in reading order or to hand that order to
    /// a reader of it.
    OrderSpanCopies,
    /// CFF glyph maps of simple fonts built from their programs.
    CffGidMapBuilds,
    /// Graphics-state styles (names, dash array, spot inks, soft mask)
    /// copied to save or restore a state: a save shares the style of the saves
    /// with the same one, a restore moves it back where it is unchanged.
    StateStyleCopies,
    /// Runs on a nearby baseline visited by row snapping's per-run checks
    /// (a run continuing one of its type, a run stacked over another).
    BaselineNeighbours,
    /// One-glyph runs of a column compared to find the pieces of a stacked
    /// delimiter.
    StackedPieceComparisons,
    /// Run ends entered in the full end index the row snapping reads only
    /// when a script row's nearness is undecided.
    EndEntries,
    /// Rails of flush-right entries looked for under a candidate column cut.
    RailSearches,
    /// Seeks into the row snapping's sets by baseline and top for the
    /// nearest row.
    RowSeeks,
    /// Runs entered in the row snapping's indexes for scripts (the runs by
    /// baseline, the one-glyph runs by column).
    SnapIndexEntries,
    /// Runs a tagged page leaves unclaimed by its structure tree, ordered
    /// by the XY-cut.
    UnclaimedRunsOrdered,
    /// Unclaimed runs copied to be ordered.
    UnclaimedRunClones,
    /// Nodes the XY-cut partitions.
    PartitionNodes,
    /// Tables of a node's runs by line built for its column tests.
    LineTablesBuilt,
    /// Writing-axis quadrants worked out for a sort.
    QuadrantKeys,
    /// Column cuts read with the header over them.
    ColumnCuts,
    /// Body sizes measured over a node's runs.
    BodySizeScans,
    /// Bands between horizontal rules searched for a table of their own.
    RuleBandDetections,
    /// Tables tested for cells that are each a ruled box.
    RuledBoxTests,
    /// Tables tested for validity (enough filled cells, real columns).
    ValidTableChecks,
    /// Runs copied to ask about the page with its tables' runs on it.
    PageSetCopies,
    /// Image samples expanded to RGBA at the image's own resolution, before
    /// it is scaled to where it is drawn.
    RgbaSamplesExpanded,
    /// Image XObjects decoded (inflated, decoded and colour-converted).
    ImageDecodes,
    /// Entries of a dictionary copied by resolving it to an owned object
    /// (`resolve_object`): a resource `/XObject` dictionary copied to look
    /// up the XObject one `Do` names was n² on a page of n XObjects.
    DictEntriesCopiedByResolve,
    /// Form XObject content streams parsed into operators.
    FormContentParses,
    /// Type 3 glyph descriptions parsed into operators.
    Type3DescriptionParses,
    /// Soft masks rendered into a mask raster.
    SoftMaskRenders,
    /// Bytes of the page raster copied to compose one paint.
    PaintSnapshotBytes,
    /// Type 1 font programs parsed (decrypted, their charstrings read).
    Type1ProgramParses,
    /// Glyph outlines built from a font program (a charstring interpreted, a
    /// `glyf`/CFF outline walked) to draw one glyph.
    GlyphOutlinesBuilt,
    /// Embedded or system font faces parsed by the renderer.
    RenderFaceParses,
    /// Shaper fonts built by the renderer to shape a run.
    ShaperFontsBuilt,
    /// Shaping plans made for a face and script.
    ShapePlansBuilt,
    /// Characters made from the text of a span.
    SpanCharsBuilt,
    /// Glyphs filled from their outline onto the page.
    GlyphFills,
    /// Page-sized buffers made to draw one glyph.
    GlyphPageBuffers,
    /// Owned strings made for one glyph's text while drawing it.
    GlyphTextStrings,
    /// Plate visits a separation render drew (an ink or a knockout on one
    /// plate for one paint).
    SeparationPlateVisits,
    /// Page tree nodes (pages and intermediate nodes) loaded to find a page
    /// or to confirm the tree's page count.
    PageTreeNodeLoads,
    /// Run ends examined by row snapping as the piece a run continues.
    RowPieceLinks,
    /// Cmap entries merged to tell whether the subsets of a font family
    /// read their shared glyphs alike.
    FamilyCmapEntries,
    /// Runs read to tell whether a strip of runs beside a gutter is a group
    /// of a table's figures (the strip's runs and the runs on its rows).
    StripRowRuns,
    /// Standard-14 fonts set up to read their built-in metrics, and tables of
    /// all fourteen built for a writer.
    StandardFontSetups,
    /// The predefined CMap tables decompressed.
    PredefinedCmapUnpacks,
    /// Font dictionaries read into a font.
    FontDictReads,
    /// Fonts looked up for the resources of a page being drawn.
    FontsReadForPage,
    /// Embedded fonts read for a conversion.
    FontsTakenOut,
    /// Encoders set up to compress streams.
    CompressorSetups,
    /// Indirect objects copied for a caller that asked for one of its own.
    ObjectCopies,
    /// Content streams parsed into operators.
    ContentStreamParses,
    /// Drawn pages encoded as PNG.
    PngsEncoded,
    /// Searches of a page for the separators of its columns.
    SeparatorSearches,
    /// Pairs of blocks asked whether one is the strip of labels, or of
    /// notes, of the other.
    StripPairs,
    /// Pixels a gradient shader is asked to work out.
    GradientPixels,
    /// Stops given to a gradient shader, which looks through them at every
    /// pixel.
    GradientStops,
    /// Stitching functions read with their arrays.
    StitchingReads,
    /// Items of arrays read to tell fonts from one another.
    FontValues,
    /// References followed to tell fonts from one another.
    FontReferences,
    /// Spans looked at for the place of a match.
    SpansSearched,
    /// Paths copied for the clip that a `W` makes of them.
    ClipPathCopies,
    /// Documents opened, from a file or from bytes.
    DocumentsOpened,
    /// Declarations of matching rules read by the style cascade.
    CascadeDeclarations,
    /// Blocks of several words that a short one is measured against, to find the one that it
    /// stands inside.
    InsetHostsMeasured,
    /// Values counted to find the size of the object that holds them. The last kind:
    /// the table of counts ends with it.
    ValuesMeasured,
}

#[cfg(any(test, feature = "test-support"))]
const KINDS: usize = Work::ValuesMeasured as usize + 1;

#[cfg(any(test, feature = "test-support"))]
fn slot(w: Work) -> usize {
    w as usize
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static COUNTS: std::cell::Cell<[usize; KINDS]> = const { std::cell::Cell::new([0; KINDS]) };
}

/// Count `n` units of `w` on this thread.
#[inline]
pub(crate) fn add(w: Work, n: usize) {
    #[cfg(any(test, feature = "test-support"))]
    COUNTS.with(|c| {
        let mut all = c.get();
        all[slot(w)] = all[slot(w)].saturating_add(n);
        c.set(all);
    });
    let _ = (w, n);
}

/// The work of kind `w` this thread has done since the last [`reset`].
/// Test support only.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn count(w: Work) -> usize {
    COUNTS.with(|c| c.get()[slot(w)])
}

/// Start this thread's counts again from zero. Test support only.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn reset() {
    COUNTS.with(|c| c.set([0; KINDS]));
}

/// Documents opened by this process, on every thread: a count the per-thread
/// counts cannot keep for work spread over a thread pool. Test support only.
#[cfg(any(test, feature = "test-support"))]
static DOCUMENT_OPENS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Note that a document was opened (counted only where counts are kept).
#[inline]
pub(crate) fn note_document_open() {
    #[cfg(any(test, feature = "test-support"))]
    DOCUMENT_OPENS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The documents this process has opened, on every thread. A test reading it
/// runs alone in its own binary. Test support only.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn document_opens() -> usize {
    DOCUMENT_OPENS.load(std::sync::atomic::Ordering::Relaxed)
}
