using System;
using System.Collections;
using System.Collections.Generic;
using PdfOxide.Core;

namespace PdfOxide.Internal
{
    // The lazy view behind Pages. The page count is read once, when the view is made,
    // so the view is a snapshot of the page list as the array it replaced was: Count and
    // indexing make no native call, and they keep working after the document is
    // disposed (the pages then refuse to read). Each Page is made only when reached.
    internal sealed class PageList : IReadOnlyList<Page>
    {
        private readonly PdfDocument _doc;

        internal PageList(PdfDocument doc)
        {
            _doc = doc;
            Count = doc.PageCount;
        }

        public int Count { get; }

        public Page this[int index]
        {
            get
            {
                if ((uint)index >= (uint)Count)
                    throw new ArgumentOutOfRangeException(nameof(index));
                return new Page(_doc, index);
            }
        }

        public IEnumerator<Page> GetEnumerator()
        {
            for (var i = 0; i < Count; i++)
                yield return new Page(_doc, i);
        }

        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
