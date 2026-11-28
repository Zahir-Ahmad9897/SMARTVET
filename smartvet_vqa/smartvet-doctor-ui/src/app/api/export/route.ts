import { NextRequest, NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import { getAllReviews, calculateReviewStats } from '@/lib/reviews';

export async function GET(req: NextRequest) {
  try {
    const { searchParams } = new URL(req.url);
    const format = searchParams.get('format') || 'csv';

    const dir = path.resolve(process.cwd(), 'data');
    if (format === 'json') {
      const reviews = getAllReviews();
      const stats = calculateReviewStats(reviews);
      const jsonContent = JSON.stringify({ metadata: stats, reviews }, null, 2);
      return new NextResponse(jsonContent, {
        headers: {
          'Content-Type': 'application/json',
          'Content-Disposition': 'attachment; filename="smartvet_doctor_reviews.json"',
        },
      });
    }

    // CSV format
    const csvPath = path.join(dir, 'review_sample.csv');
    if (fs.existsSync(csvPath)) {
      const csvData = fs.readFileSync(csvPath, 'utf-8');
      return new NextResponse(csvData, {
        headers: {
          'Content-Type': 'text/csv; charset=utf-8',
          'Content-Disposition': 'attachment; filename="review_sample.csv"',
        },
      });
    }

    return NextResponse.json({ error: 'No reviews found to export' }, { status: 404 });
  } catch (err: any) {
    return NextResponse.json({ error: err.message }, { status: 500 });
  }
}
