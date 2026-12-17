function setupWorkspace() {
    // The Gradio checkbox group is still the source of truth for all selections.
    // Filter the rendered rows only: numbers/UUIDs and off-screen selections must not move.
    if (window.__w4ndWorkspace) return;
    window.__w4ndWorkspace = true;
    const get = id => document.getElementById(id);
    const write = (id, text) => {
        const node = get(id);
        if (node && node.textContent !== text) node.textContent = text;
    };
    const sendSelection = (index, mode) => {
        const field = get('editor-number-click')?.querySelector('textarea, input');
        if (!field) return;
        field.value = [index, mode, Date.now()].join(',');
        field.dispatchEvent(new Event('input', { bubbles: true }));
    };
    const maskRows = () => Array.from(get('mask-list')?.querySelectorAll('label') || []);
    let previous = '';
    const sync = () => {
        const search = get('mask-search'), list = get('mask-list');
        if (!search || !list) return;
        const query = search.value.toLowerCase().trim();
        const rows = maskRows(), selected = [];
        let visible = 0;
        rows.forEach((row, index) => {
            const text = row.textContent.trim();
            const id = text.split(/\s+/)[0].replace(/^#/, '');
            const matches = /^#?\d+(?:-\d+)?$/.test(query)
                ? (id === query.replace(/^#/, '') || id.startsWith(query.replace(/^#/, '') + '-'))
                : text.toLowerCase().includes(query);
            row.hidden = !matches;
            if (matches) visible++;
            row.dataset.index = index + 1;
            row.toggleAttribute('data-part', /^\d+-\d+$/.test(id));
            row.toggleAttribute('data-parent', /^\d+\s/.test(text));
            if (row.querySelector('input:checked')) selected.push(row);
        });
        const found = get('mask-not-found');
        if (found) found.hidden = !query || visible !== 0;
        const name = selected.length === 1 ? selected[0].textContent.trim() : '';
        const total = rows.length, picked = selected.length;
        write('selection-count', (query ? visible + ' shown · ' : '') + picked + ' / ' + total + ' selected');
        write('active-mask', name || (picked ? picked + ' selected' : total ? 'Choose a mask' : 'No masks'));
        const active = get('active-mask');
        if (active) active.title = name || 'Click a row to focus; use the checkboxes to select more than one.';
        if (name && previous !== name && !selected[0].hidden) {
            // Do not use scrollIntoView here: it also jumps the entire page on a phone.
            const a = selected[0].getBoundingClientRect(), b = list.getBoundingClientRect();
            if (a.top < b.top || a.bottom > b.bottom) list.scrollTop += a.top - b.top - (b.height - a.height) / 2;
        }
        previous = name;
    };
    let pending = false;
    const update = () => {
        if (pending) return;
        pending = true;
        requestAnimationFrame(() => { pending = false; sync(); });
    };
    document.addEventListener('input', e => {
        if (e.target.id === 'mask-search') {
            const list = get('mask-list');
            if (list) list.scrollTop = 0;
            update();
        } else if (e.target.closest('#mask-list')) update();
    });
    document.addEventListener('keydown', e => {
        if (e.target.id !== 'mask-search') return;
        if (e.key === 'Escape') {
            e.target.value = '';
            update();
            e.target.blur();
        } else if (e.key === 'Enter') {
            e.preventDefault();
            sync();
            const row = maskRows().find(r => !r.hidden);
            if (row) {
                sendSelection(row.dataset.index, 'focus');
                e.target.blur();
            }
        }
    });
    document.addEventListener('click', e => {
        const tool = e.target.closest('#canvas-toolbar button[data-view]');
        const canvas = get('refine_image');
        if (tool && canvas) {
            const action = tool.dataset.view;
            if (action === 'fit') canvas._fitImage?.();
            if (action === 'next' || action === 'prev') sendSelection(0, action);
            if (action === 'ids' && canvas._hover) {
                canvas._hover.hideIDs = !canvas._hover.hideIDs;
                tool.setAttribute('aria-pressed', String(!canvas._hover.hideIDs));
                canvas._paint();
            }
            return;
        }
        const row = e.target.closest('#mask-list label');
        if (!row || !row.dataset.index || e.target.closest('input') || e.ctrlKey || e.metaKey || e.shiftKey) return;
        // Clicking the text is a one-step single selection + zoom. The ordinary
        // checkbox and its keyboard controls stay available for multi-selection.
        e.preventDefault();
        e.stopPropagation();
        sendSelection(row.dataset.index, 'focus');
    }, true);
    const observer = new MutationObserver(changes => {
        if (changes.some(c => c.target.closest?.('#mask-list, #editor-hover-data, #editor-screen') ||
            Array.from(c.addedNodes).some(n => n.nodeType === 1 && (n.id === 'mask-list' || n.querySelector('#mask-list'))))) {
            update();
        }
    });
    observer.observe(document.body, { childList: true, subtree: true });
    update();
}
