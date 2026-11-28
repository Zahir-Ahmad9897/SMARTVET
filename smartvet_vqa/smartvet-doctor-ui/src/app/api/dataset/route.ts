import { NextRequest, NextResponse } from 'next/server';
import { loadDatasetItems, loadQAData } from '@/lib/dataset';
import { getAllReviews } from '@/lib/reviews';
import { loadChatGPTChanges } from '@/lib/chatgpt-changes';
import { CHATGPT_FILTERS } from '@/lib/types';

export async function GET(req: NextRequest) {
  try {
    const { searchParams } = new URL(req.url);
    const id = searchParams.get('id');
    const split = searchParams.get('split') || 'all';
    const disease = searchParams.get('disease') || 'all';
    const status = searchParams.get('status') || 'all';
    const changeFilter = searchParams.get('changes') || 'all';
    if (!CHATGPT_FILTERS.some(([value]) => value === changeFilter)) {
      return NextResponse.json({ error: 'Unknown ChatGPT change filter' }, { status: 400 });
    }
    const search = (searchParams.get('search') || '').toLowerCase().trim();
    const page = parseInt(searchParams.get('page') || '1', 10);
    const limit = parseInt(searchParams.get('limit') || '50', 10);
    const includeQA = searchParams.get('include_qa') === 'true';

    const allItems = loadDatasetItems();
    const reviews = getAllReviews();
    const qaMap = includeQA || id ? loadQAData() : null;
    const changeData = loadChatGPTChanges();

    // Single item lookup
    if (id) {
      const item = allItems.find((it) => it.id.toLowerCase() === id.toLowerCase());
      if (!item) {
        return NextResponse.json({ error: 'Item not found' }, { status: 404 });
      }
      const qas = (qaMap?.get(item.id) || []).map((qa) => {
        const change = changeData.changes.get(qa.index);
        // Match identity as well as row number before showing historical text.
        const matches = change?.image_id === item.id && change.question === qa.question && change.type === qa.type;
        return { ...qa, chatgpt_change: matches ? change : undefined };
      });
      const review = reviews[item.id];
      return NextResponse.json({
        item: {
          ...item,
          qas,
          review,
          chatgpt_review: changeData.images.get(item.id),
        },
        changes_available: changeData.available,
      });
    }

    // Filter items
    let filtered = allItems.filter((item) => {
      if (split !== 'all' && item.split !== split) return false;
      if (disease !== 'all' && item.disease !== disease) return false;
      const correction = changeData.images.get(item.id);
      if (changeFilter !== 'all' && !correction) return false;
      if (changeFilter === 'changed' && !correction?.changed_answers) return false;
      if (changeFilter === 'unchanged' && correction?.changed_answers !== 0) return false;
      if (changeFilter === 'flagged' && !correction?.flags.length) return false;
      if (changeFilter.startsWith('hold_') && !correction?.flags.includes(changeFilter)) return false;

      const rev = reviews[item.id];
      const itemStatus = rev ? rev.verdict : 'unreviewed';
      if (status !== 'all' && itemStatus !== status) return false;

      if (search) {
        const inId = item.id.toLowerCase().includes(search);
        const inFindings = item.visible_findings.toLowerCase().includes(search);
        const inDiag = item.diagnosis.toLowerCase().includes(search);
        const inRegion = item.region.toLowerCase().includes(search);
        if (!inId && !inFindings && !inDiag && !inRegion) return false;
      }

      return true;
    });

    const total = filtered.length;
    const startIndex = (page - 1) * limit;
    const paginatedItems = filtered.slice(startIndex, startIndex + limit).map((item) => {
      const review = reviews[item.id];
      const qas = qaMap ? qaMap.get(item.id) || [] : undefined;
      return {
        ...item,
        review,
        qas,
        chatgpt_review: changeData.images.get(item.id),
      };
    });

    return NextResponse.json({
      total,
      page,
      limit,
      total_pages: Math.ceil(total / limit),
      items: paginatedItems,
      changes_available: changeData.available,
    });
  } catch (error: any) {
    console.error('API /dataset error:', error);
    return NextResponse.json({ error: error.message || 'Internal server error' }, { status: 500 });
  }
}
